"""Load Kimi K3's native MXFP4 checkpoint straight into Megatron: no BF16 copy, no torch_dist.

`--custom-megatron-init-path miles_dpo.mxfp4_load.install` with `--load <native MXFP4 HF dir>`.
Miles loads an HF directory through mbridge (`_load_hf_weights_with_mbridge`), and Miles' K3
bridge refuses packed experts ("requires the experts to be converted from MXFP4"). This wraps the
bridge's safetensors reader so that each `.weight_packed`/`.weight_scale` pair reads as one BF16
`.weight`, dequantized with Miles' own `dequantize_mxfp4` (exact: every FP4 value times its E8M0
scale is a BF16 number). The idea is Modal Dojo's `hf_mxfp4_dequant.py`, adapted to this image.

For the full K3 this replaces two 5.6 TB steps (MXFP4 -> BF16 HF, then BF16 -> torch_dist) and
reads 1.55 TB per load instead of 5.6 TB.
"""

import json
import os

import torch

PACKED, SCALE, WEIGHT = ".weight_packed", ".weight_scale", ".weight"


def group_size(hf_dir: str) -> int:
    with open(os.path.join(hf_dir, "config.json")) as f:
        config = json.load(f)
    quant = config.get("text_config", config).get("quantization_config") or {}
    if not quant:
        return 0
    assert quant.get("format") == "mxfp4-pack-quantized", quant.get("format")
    return int(quant["config_groups"]["group_0"]["weights"]["group_size"])


def rewrite_index(index: dict[str, str]) -> dict[str, str]:
    """Each packed/scale pair appears once, as `<name>.weight`."""
    out = {}
    for name, filename in index.items():
        if name.endswith(SCALE):
            assert name.removesuffix(SCALE) + PACKED in index, f"orphan scale {name}"
            continue
        if name.endswith(PACKED):
            assert name.removesuffix(PACKED) + SCALE in index, f"no scale for {name}"
            name = name.removesuffix(PACKED) + WEIGHT
        out[name] = filename
    return out


class DequantIO:
    """mbridge SafeTensorIO with packed MXFP4 weights presented as BF16."""

    def __init__(self, io):
        self._io = io
        self.hf_dir = io.hf_dir
        self.origin_index = io.origin_index
        self.group = group_size(io.hf_dir)
        self.index = rewrite_index(io.index)
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )

    def _packed(self, name: str) -> str | None:
        packed = name.removesuffix(WEIGHT) + PACKED
        return packed if name.endswith(WEIGHT) and packed in self._io.index else None

    def load_some_hf_weight(self, names: list[str]) -> dict:
        from miles.utils.mxfp4 import dequantize_mxfp4

        raw = []
        for name in names:
            packed = self._packed(name)
            raw += [packed, name.removesuffix(WEIGHT) + SCALE] if packed else [name]
        got = self._io.load_some_hf_weight(raw)
        out = {}
        for name in names:
            packed = self._packed(name)
            if packed is None:
                out[name] = got[name]
                continue
            scale = got[name.removesuffix(WEIGHT) + SCALE]
            weight = dequantize_mxfp4(
                got[packed].to(self.device), scale.to(self.device), self.group
            )
            out[name] = weight.cpu()  # mbridge expects host tensors, as read from disk
        return out

    def load_one_hf_weight(self, name: str) -> torch.Tensor:
        return self.load_some_hf_weight([name])[name]

    def load_hf_weight_names(self) -> list[str]:
        return list(self.index)

    def __getattr__(self, attr):
        return getattr(self._io, attr)


def install(args=None) -> None:
    """Megatron init hook: make Miles' K3 bridge read MXFP4 directories through DequantIO."""
    from mbridge.core.safetensor_io import SafeTensorIO
    from miles_plugins.mbridge.kimi_k3 import KimiK3Bridge

    def get_io(self, weights_path: str):
        io = SafeTensorIO(self._get_actual_hf_path(weights_path))
        if not any(name.endswith(PACKED) for name in io.index):
            return io
        print(f"[miles_dpo.mxfp4_load] dequantizing MXFP4 weights from {io.hf_dir}", flush=True)
        return DequantIO(io)

    KimiK3Bridge._get_safetensor_io = get_io
