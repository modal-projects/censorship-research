"""The SGLang fork image without model-specific layers, copied unchanged from
eval_campaign/fork_image.py; used by glm53/v2th_serving.py.

Identical first layers to dsv41_image.build_image(): SGLang 0.5.23 (SGLANG_BASE_IMAGE_ID)
overlaid with Spindle's production fork SGLANG_FORK_COMMIT, which is the
`sglang-v0.5.23-SGLANG_FORK_COMMIT` inference image named by Spindle's GLM-5.3 and DeepSeek LoRA recipes.
"""

import hashlib
import json
from pathlib import Path

import modal

STEERING = Path(
    "SGLANG_FORK_SOURCE_DIR"
)
VENDOR = STEERING / "sglang-fork-source"
VENDOR_MANIFEST = STEERING / "vendor-source-manifest.json"
FORK_COMMIT = "SGLANG_FORK_COMMIT"
BASE_IMAGE = "SGLANG_BASE_IMAGE_ID"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_overlay():
    """The python manifest covers .py sources; the rust manifest covers every file."""
    manifest = json.loads(VENDOR_MANIFEST.read_text())
    if manifest["source_commit"] != FORK_COMMIT:
        raise ValueError("Vendored SGLang overlay is not the pinned fork commit")
    for part in ("python", "rust"):
        actual = {
            str(p.relative_to(VENDOR / part)): sha256(p)
            for p in (VENDOR / part).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and (part == "rust" or p.suffix == ".py")
        }
        if actual != manifest[part + "_sha256"]:
            raise ValueError(f"Overlay {part} differs from the fork manifest")


def build_base_image():
    return (
        modal.Image.from_id(BASE_IMAGE)
        .env({"SGLANG_RUST_BUILD_MODE": "auto"})
        .add_local_dir(VENDOR / "python", "/tmp/sglang-overlay/python", copy=True)
        .add_local_dir(VENDOR / "rust", "/tmp/sglang-overlay/rust", copy=True)
        .run_commands(
            "cp -a /tmp/sglang-overlay/python/. /sgl-workspace/sglang/python/",
            "rm -rf /sgl-workspace/sglang/rust",
            "cp -a /tmp/sglang-overlay/rust /sgl-workspace/sglang/rust",
            "python -c 'from sglang.srt.mem_cache.rust_tree_core.extension import bindings; "
            'assert hasattr(bindings.RustUnifiedTreeCoreBinding, "routing_snapshot_delta"); '
            "import pathlib, shutil; "
            'shutil.copy(bindings.__file__, "/sgl-workspace/sglang/python/sglang/srt/" '
            '"mem_cache/rust_tree_core/" '
            "+ pathlib.Path(bindings.__file__).name)'",
            "rm -rf /root/.cache/sglang/rust_extensions /tmp/sglang-overlay",
        )
        .env({"SGLANG_RUST_BUILD_MODE": "never"})
    )
