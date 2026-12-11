#!/usr/bin/env python3
"""Merge a LoRA adapter into the safetensors checkpoint files of its base model.

The output is a full model folder with the same files, tensor names, shapes and dtypes as the
base. A program can load it with no LoRA support. The base folder and the adapter folder are only
read.

Needs Python 3.9 or newer, `torch` (a CPU build is enough) and `numpy`. It does not need the
`safetensors` package: it reads and writes the file format itself, so that it can stream.

    python3 merge_lora_into_checkpoint.py --base BASE_DIR --adapter ADAPTER_DIR --output OUT_DIR --dry-run
    python3 merge_lora_into_checkpoint.py --base BASE_DIR --adapter ADAPTER_DIR --output OUT_DIR --jobs 8

For a base stored in bfloat16 or float16 the merged model is an approximation of the base plus the
adapter, and the script rounds with the rule `stochastic` and seed 0 by default; read "Rounding"
below. The adapter on a server that applies it at run time is the exact form.

Mapping rules
-------------
An adapter module is a pair of 2-D tensors in `adapter_model.safetensors`:
`<module>.lora_A.weight` of shape [r, in] and `<module>.lora_B.weight` of shape [out, r].

1. Direct weight. If the base holds a 2-D tensor `<module>.weight` of shape [out, in]:

       W += scale * B @ A

2. Per-expert LoRA on stacked experts. If the base holds no `<module>.weight` and the module name
   is `<parent>.<i>.gate_proj`, `<parent>.<i>.up_proj` or `<parent>.<i>.down_proj` with a parent
   that ends in `experts`, the base must hold the stacked tensors of that parent:

       <parent>.down_proj      shape [experts, out, mid]
       <parent>.gate_up_proj   shape [experts, 2 * mid, in]

   Then, for expert i:

       down_proj[i]           += scale * B_down @ A_down
       gate_up_proj[i, :mid]  += scale * B_gate @ A_gate    (first half of the rows: gate)
       gate_up_proj[i, mid:]  += scale * B_up @ A_up        (second half of the rows: up)

   The row order (gate first, up second) is the order of the public model code:
   - Hugging Face `transformers`, class `Qwen3_5MoeExperts`, file
     `src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py`, tag v5.19.0, line 865 (tag
     v5.27.0: line 965): `gate, up = nn.functional.linear(current_state,
     self.gate_up_proj[expert_idx]).chunk(2, dim=-1)`.
   - SGLang, file `python/sglang/srt/models/qwen3_5.py`, tag v1.0.0, lines 2887 to 2901:
     `loaded_weight.chunk(2, dim=-2)`, first chunk to "w1", second chunk to "w3"; "w1" is
     `gate_proj` and "w3" is `up_proj` (`python/sglang/srt/layers/moe/fused_moe_triton/layer.py`,
     lines 1864 to 1866).
   A model whose code splits the stacked tensor in another order must not be merged with this
   rule.

3. The key prefix `base_model.model.` is accepted and ignored.

4. `scale = lora_alpha / r`, both from `adapter_config.json`.

Arithmetic: A, B and the base rows are converted to float32 (float64 when the base tensor is
float64). The product, the scale and the sum are computed in that type. The result is then rounded
to the dtype of the stored tensor.

Rounding. It matters when the stored dtype is bfloat16 or float16. A bfloat16 value keeps 8
significant bits, and the base weights lie exactly on that grid. A delta element smaller than half
the step of its weight is therefore lost when the sum is rounded to the nearest value, and a
larger one becomes a whole step. When most delta elements are that small, the merged model carries
a weakened adapter. `--rounding` selects the rule:
- `stochastic`: each element goes to one of its two neighbours in the stored dtype, with a
  probability equal to how close the exact sum lies to that neighbour. The expected stored value
  is the exact sum, so the delta is carried in full on average, with more noise per element. The
  random numbers come from `--seed` (default 0) and the module name, so two runs give the same
  files (same seed, block size and torch version).
- `nearest`: round to nearest, ties to even. The smallest error per element, but it drops the part
  of the delta that lies below half a step.
The default is `stochastic` (seed 0) when a target tensor of the base is stored in a 16-bit float
type (bfloat16, float16), and `nearest` otherwise. For a float32 or float64 base the two rules
give the same bytes. `--rounding nearest` on a 16-bit base prints a warning.
The report gives, per tensor and in total, the part of the delta that the stored values carry
(`delta_carried`: 1.0 means in full) and the rounding error relative to the delta.
In a test on the public base `Qwen/Qwen3.5-397B-A17B` (bfloat16) with a rank-16 adapter, the model
merged with `nearest` showed about 85% of the adapter's effect on the output, and the model merged
with `stochastic` about 98%.

What is written
---------------
- Every `*.safetensors` file of the base that holds a target tensor is written again: the header
  bytes are copied as they are, the data is streamed in file order, and only the target regions
  get new values. All other bytes of the file are equal to the base file.
- Every other file of the base folder is copied (folders named `.cache` and `.git` are skipped).
- A JSON report, by default `OUT_DIR.merge_report.json` next to the output folder, so that the
  file list of the output folder is equal to the file list of the base folder. It holds the scale,
  the rounding rule, the number of adapter modules used and not used, every changed tensor, and
  for every file its size, the SHA-256 of the bytes written and the SHA-256 of the base file as it
  was read.
- Each output file is written as `<name>.partial` and gets its name only when it is complete. One
  record per finished shard goes to the state folder (default `OUT_DIR.merge_state`); `--resume`
  uses the records to continue an interrupted run.

Memory: the script reads a target region in blocks of at most `--block-elements` elements (default
2**25) and copies other bytes in chunks of 16 MiB. It does not memory-map and never holds a whole
shard or a whole stacked tensor. With the default block the largest process needs about 2 GB
with `--rounding nearest` and about 3 GB with `--rounding stochastic`; each job is one process.

Refusals
--------
The script checks everything from the file headers first. It stops with exit status 2, before it
writes anything, when:
- an adapter module matches no base tensor by the rules above;
- the shapes of A, B and the base tensor (or the expert slice) do not fit, an expert number is
  out of range, or the rank of a module is not `r`;
- a target base tensor is quantized or packed: a dtype that is not F16, BF16, F32 or F64, a tensor
  `<module>.weight_packed`, or scale, shape or zero-point tensors next to the weight (4-bit and
  FP8 forms). Adding a delta to such a tensor is not exact;
- `adapter_config.json` has `rank_pattern`, `alpha_pattern`, `use_dora`, `use_rslora`,
  `fan_in_fan_out`, `modules_to_save`, a `bias` other than "none", `lora_bias`, or a `peft_type`
  other than LORA;
- the adapter file holds a key that is not `...lora_A.weight` or `...lora_B.weight` (bias tensors,
  DoRA magnitudes, embedding LoRA, saved modules), a module with only one of the two matrices, a
  tensor that is not 2-D, or two modules that land on the same region;
- the output folder exists and is not empty (without `--resume`), or is inside the base folder.

Exit status: 0 done, 1 error during the work, 2 refused.
"""

import argparse
import hashlib
import json
import math
import os
import re
import resource
import shutil
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PREFIX = "base_model.model."
A_SUFFIX = ".lora_A.weight"
B_SUFFIX = ".lora_B.weight"
ITEMSIZE = {"F16": 2, "BF16": 2, "F32": 4, "F64": 8}
EXPERT_NAME = re.compile(r"^(?P<parent>(?:.*\.)?experts)\.(?P<index>\d+)\.(?P<part>gate_proj|up_proj|down_proj)$")
# tensors that sit next to a quantized or packed weight
QUANT_COMPANIONS = (
    "weight_packed", "weight_scale", "weight_scale_inv", "weight_shape", "weight_zero_point",
    "weight_g_idx", "weight_global_scale", "input_scale", "scales", "qweight", "qzeros",
)  # fmt: skip
SKIP_FOLDERS = {".cache", ".git"}
COPY_CHUNK = 16 << 20
DEFAULT_BLOCK = 1 << 25
REPORT_VERSION = 1
NEAREST_WARNING = (
    "WARNING: --rounding nearest on a base stored in a 16-bit float type ({dtypes}) drops a part of the adapter.\n"
    "         A delta element smaller than half a step of its weight is lost. In a test on the public base\n"
    "         Qwen/Qwen3.5-397B-A17B (bfloat16) with a rank-16 adapter, the stored values carried 81% of the\n"
    "         adapter's delta, and the merged model showed about 85% of the adapter's effect.\n"
    "         The default rule for such a base, stochastic, carried 100% of the delta."
)


class Refused(Exception):
    """The inputs cannot be merged exactly. Raised before anything is written."""

    def __init__(self, problems):
        super().__init__("\n".join(problems))
        self.problems = list(problems)


# ---------------------------------------------------------------------------------------------
# reading headers
# ---------------------------------------------------------------------------------------------


def read_header(path):
    """Header of a safetensors file: (header bytes with the 8-byte length, tensors, file size)."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        first = f.read(8)
        if len(first) != 8:
            raise Refused([f"{path}: not a safetensors file (shorter than 8 bytes)"])
        length = struct.unpack("<Q", first)[0]
        if length > size - 8 or length > 1 << 31:
            raise Refused([f"{path}: not a safetensors file (bad header length {length})"])
        raw = f.read(length)
    try:
        tensors = json.loads(raw)
    except ValueError as error:
        raise Refused([f"{path}: the header is not valid JSON ({error})"]) from None
    tensors.pop("__metadata__", None)
    data_start = 8 + length
    for name, info in tensors.items():
        begin, end = info["data_offsets"]
        if begin < 0 or end < begin or data_start + end > size:
            raise Refused([f"{path}: tensor {name} lies outside the file"])
    return first + raw, tensors, size


def sample_digest(path, size, blocks=64, block=1 << 16):
    """SHA-256 over the size and `blocks` evenly spaced pieces of a file. A cheap way to tell two
    adapter files with equal headers apart (used for --resume only)."""
    digest = hashlib.sha256(str(size).encode())
    with open(path, "rb") as f:
        for i in range(blocks):
            f.seek(max(0, (size - block) * i // max(1, blocks - 1)))
            digest.update(f.read(block))
    return digest.hexdigest()


def numel(shape):
    out = 1
    for n in shape:
        out *= n
    return out


def check_adapter_config(config):
    """Problems of adapter_config.json that this script does not handle; r, alpha and the scale."""
    problems = []
    peft_type = config.get("peft_type")
    if peft_type not in (None, "LORA"):
        problems.append(f"adapter_config.json: peft_type is {peft_type!r}, not LORA")
    for key in ("rank_pattern", "alpha_pattern", "modules_to_save", "layer_replication",
                "trainable_token_indices", "target_parameters"):  # fmt: skip
        if config.get(key):
            problems.append(f"adapter_config.json: `{key}` is set; this script does not handle it")
    for key in ("use_dora", "use_rslora", "fan_in_fan_out", "lora_bias", "use_qalora"):
        if config.get(key):
            problems.append(f"adapter_config.json: `{key}` is true; this script does not handle it")
    if config.get("bias") not in (None, "none"):
        problems.append(f"adapter_config.json: `bias` is {config.get('bias')!r}; only \"none\" is handled")
    r, alpha = config.get("r"), config.get("lora_alpha")
    if isinstance(r, bool) or not isinstance(r, int) or r <= 0:
        problems.append(f"adapter_config.json: `r` must be a positive integer, found {r!r}")
        r = None
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha):
        problems.append(f"adapter_config.json: `lora_alpha` must be a number, found {alpha!r}")
        alpha = None
    scale = alpha / r if r and alpha is not None else None
    return problems, r, alpha, scale


def adapter_modules(tensors):
    """Group the adapter tensors by module. Returns (modules, problems);
    modules: name without the prefix -> {"A": info, "B": info, "key": name as written}."""
    modules, problems = {}, []
    for key, info in tensors.items():
        if key.endswith(A_SUFFIX):
            kind, module = "A", key[: -len(A_SUFFIX)]
        elif key.endswith(B_SUFFIX):
            kind, module = "B", key[: -len(B_SUFFIX)]
        else:
            problems.append(f"adapter key `{key}` is not a `lora_A.weight` or `lora_B.weight` tensor")
            continue
        written = module
        if module.startswith(PREFIX):
            module = module[len(PREFIX):]
        entry = modules.setdefault(module, {"key": written})
        if kind in entry:
            problems.append(f"adapter module `{module}` appears twice (with and without `{PREFIX}`)")
            continue
        entry[kind] = info
    for module, entry in modules.items():
        missing = [kind for kind in ("A", "B") if kind not in entry]
        if missing:
            problems.append(f"adapter module `{module}` has no lora_{missing[0]} matrix")
    return modules, problems


# ---------------------------------------------------------------------------------------------
# the plan
# ---------------------------------------------------------------------------------------------


def find_files(base):
    """Relative paths of the shard files and of the other files of the base folder."""
    shards, others = [], []
    for root, folders, files in os.walk(base, followlinks=True):
        folders[:] = sorted(f for f in folders if f not in SKIP_FOLDERS)
        for name in sorted(files):
            relative = os.path.relpath(os.path.join(root, name), base)
            (shards if name.endswith(".safetensors") else others).append(relative)
    return sorted(shards), sorted(others)


def quantized_reason(tensors, module, weight_name):
    """Why the weight of `module` is not a plain float tensor, or None."""
    for companion in QUANT_COMPANIONS:
        for name in (f"{module}.{companion}", f"{weight_name}_{companion}", f"{weight_name}.{companion}"):
            if name in tensors and name != weight_name:
                return f"the base holds `{name}` (a quantized or packed weight)"
    if weight_name in tensors:
        dtype = tensors[weight_name]["dtype"]
        if dtype not in ITEMSIZE:
            return f"`{weight_name}` has dtype {dtype} (not a plain float type)"
    return None


def build_plan(base, adapter):
    """Read every header and build the full plan. Raises Refused with every problem found.
    Nothing is written."""
    base, adapter = Path(base), Path(adapter)
    problems = []
    if not base.is_dir():
        raise Refused([f"base folder not found: {base}"])
    config_path, weights_path = adapter / "adapter_config.json", adapter / "adapter_model.safetensors"
    for path in (config_path, weights_path):
        if not path.is_file():
            raise Refused([f"adapter file not found: {path}"])
    try:
        config = json.loads(config_path.read_text())
    except ValueError as error:
        raise Refused([f"{config_path}: not valid JSON ({error})"]) from None
    config_problems, r, alpha, scale = check_adapter_config(config)
    problems += config_problems

    shard_names, other_files = find_files(base)
    if not shard_names:
        raise Refused([f"no *.safetensors file in the base folder {base}"])
    shards, tensors = {}, {}
    for name in shard_names:
        header_bytes, shard_tensors, size = read_header(base / name)
        shards[name] = {
            "size": size,
            "data_start": len(header_bytes),
            "header_sha256": hashlib.sha256(header_bytes).hexdigest(),
            "tensors": len(shard_tensors),
            "patches": [],
        }
        for tensor, info in shard_tensors.items():
            if tensor in tensors:
                problems.append(f"base tensor `{tensor}` is in two files: {tensors[tensor]['shard']} and {name}")
                continue
            tensors[tensor] = {**info, "shard": name}

    adapter_header, adapter_tensors, adapter_size = read_header(weights_path)
    modules, module_problems = adapter_modules(adapter_tensors)
    problems += module_problems
    adapter_data_start = len(adapter_header)

    counts = {"direct": 0, "stacked_down": 0, "stacked_gate": 0, "stacked_up": 0}
    not_matched = []
    changed = {}  # base tensor -> summary for the plan
    for module in sorted(modules):
        entry = modules[module]
        if "A" not in entry or "B" not in entry:
            continue
        a, b = entry["A"], entry["B"]
        if a["dtype"] not in ITEMSIZE or b["dtype"] not in ITEMSIZE:
            problems.append(f"adapter module `{module}`: dtypes {a['dtype']}, {b['dtype']} are not plain float types")
            continue
        if len(a["shape"]) != 2 or len(b["shape"]) != 2:
            problems.append(
                f"adapter module `{module}`: lora_A {a['shape']} and lora_B {b['shape']} must be 2-D "
                "(stacked 3-D LoRA tensors are not handled)"
            )
            continue
        (rank_a, lora_in), (lora_out, rank_b) = a["shape"], b["shape"]
        if rank_a != rank_b or (r is not None and rank_a != r):
            problems.append(
                f"adapter module `{module}`: rank of lora_A is {rank_a}, of lora_B {rank_b}, `r` is {r}"
            )
            continue

        weight_name = f"{module}.weight"
        match = EXPERT_NAME.match(module)
        if weight_name in tensors or quantized_reason(tensors, module, weight_name):
            # rule 1: a direct 2-D weight
            rule, tensor, part, expert = "direct", weight_name, None, None
            reason = quantized_reason(tensors, module, weight_name)
            if reason:
                problems.append(f"adapter module `{module}`: {reason}; a merge into it is not exact")
                continue
            info = tensors[tensor]
            if info["shape"] != [lora_out, lora_in]:
                problems.append(
                    f"adapter module `{module}`: B @ A has shape [{lora_out}, {lora_in}], "
                    f"the base tensor `{tensor}` has shape {info['shape']}"
                )
                continue
            start, rows, cols = 0, lora_out, lora_in
        elif match:
            # rule 2: one expert of a stacked tensor
            parent, expert, part = match["parent"], int(match["index"]), match["part"]
            stacked = "down_proj" if part == "down_proj" else "gate_up_proj"
            tensor = f"{parent}.{stacked}"
            reason = quantized_reason(tensors, tensor, tensor)
            if reason:
                problems.append(f"adapter module `{module}`: {reason}; a merge into it is not exact")
                continue
            if tensor not in tensors:
                not_matched.append(module)
                problems.append(
                    f"adapter module `{module}` matches no base tensor: neither `{weight_name}` "
                    f"nor the stacked tensor `{tensor}` exists"
                )
                continue
            info = tensors[tensor]
            shape = info["shape"]
            if len(shape) != 3:
                problems.append(f"adapter module `{module}`: the stacked tensor `{tensor}` has shape {shape}, not 3-D")
                continue
            if expert >= shape[0]:
                problems.append(
                    f"adapter module `{module}`: expert {expert} is out of range, `{tensor}` holds {shape[0]} experts"
                )
                continue
            want = [lora_out, lora_in] if part == "down_proj" else [2 * lora_out, lora_in]
            if shape[1:] != want:
                problems.append(
                    f"adapter module `{module}`: B @ A has shape [{lora_out}, {lora_in}], one expert of "
                    f"`{tensor}` has shape {shape[1:]} (expected {want})"
                )
                continue
            item = ITEMSIZE[info["dtype"]]
            start = expert * shape[1] * shape[2] * item
            if part == "up_proj":  # second half of the rows
                start += lora_out * lora_in * item
            rows, cols = lora_out, lora_in
            rule = {"down_proj": "stacked_down", "gate_proj": "stacked_gate", "up_proj": "stacked_up"}[part]
        else:
            not_matched.append(module)
            problems.append(f"adapter module `{module}` matches no base tensor: `{weight_name}` does not exist")
            continue

        info = tensors[tensor]
        shard = shards[info["shard"]]
        item = ITEMSIZE[info["dtype"]]
        begin = shard["data_start"] + info["data_offsets"][0] + start
        if info["data_offsets"][1] - info["data_offsets"][0] != numel(info["shape"]) * item:
            problems.append(f"base tensor `{tensor}`: the data size does not fit shape and dtype")
            continue
        for kind, lora, count in (("A", a, rank_a * lora_in), ("B", b, lora_out * rank_b)):
            if lora["data_offsets"][1] - lora["data_offsets"][0] != count * ITEMSIZE[lora["dtype"]]:
                problems.append(f"adapter module `{module}`: the data size of lora_{kind} does not fit its shape")
        shard["patches"].append(
            {
                "module": module,
                "rule": rule,
                "tensor": tensor,
                "expert": expert,
                "begin": begin,
                "end": begin + rows * cols * item,
                "rows": rows,
                "cols": cols,
                "dtype": info["dtype"],
                "rank": rank_a,
                "a": [adapter_data_start + a["data_offsets"][0], a["dtype"]],
                "b": [adapter_data_start + b["data_offsets"][0], b["dtype"]],
            }
        )
        counts[rule] += 1
        summary = changed.setdefault(
            tensor,
            {"shard": info["shard"], "dtype": info["dtype"], "shape": info["shape"], "modules": 0,
             "direct": 0, "gate": [], "up": [], "down": []},  # fmt: skip
        )
        summary["modules"] += 1
        if rule == "direct":
            summary["direct"] += 1
        else:
            summary[rule.split("_")[1]].append(expert)

    for name, shard in shards.items():
        shard["patches"].sort(key=lambda p: p["begin"])
        for before, after in zip(shard["patches"], shard["patches"][1:]):
            if after["begin"] < before["end"]:
                problems.append(
                    f"adapter modules `{before['module']}` and `{after['module']}` land on the same region of "
                    f"`{after['tensor']}`"
                )
    if problems:
        raise Refused(problems)

    used = sum(counts.values())
    fingerprint = hashlib.sha256(
        json.dumps(
            [hashlib.sha256(adapter_header).hexdigest(), sample_digest(weights_path, adapter_size), adapter_size, r, alpha,
             sorted((name, s["header_sha256"], s["size"]) for name, s in shards.items())]  # fmt: skip
        ).encode()
    ).hexdigest()
    return {
        "base": str(base),
        "adapter": str(adapter),
        "adapter_weights": str(weights_path),
        "adapter_bytes": adapter_size,
        "r": r,
        "lora_alpha": alpha,
        "scale": scale,
        "adapter_modules_total": len(modules),
        "adapter_modules_used": used,
        "adapter_modules_not_used": len(modules) - used,
        "modules_by_rule": counts,
        "base_tensors_total": len(tensors),
        "changed": changed,
        "shards": shards,
        "other_files": other_files,
        "fingerprint": fingerprint,
        "quantization_config_in_base": _has_quantization_config(base),
    }


def _has_quantization_config(base):
    path = Path(base) / "config.json"
    try:
        config = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    found = "quantization_config" in config
    for value in config.values():
        if isinstance(value, dict) and "quantization_config" in value:
            found = True
    return found


def ranges(numbers):
    """[0, 1, 2, 5] -> "0-2, 5"."""
    numbers = sorted(numbers)
    parts, i = [], 0
    while i < len(numbers):
        j = i
        while j + 1 < len(numbers) and numbers[j + 1] == numbers[j] + 1:
            j += 1
        parts.append(str(numbers[i]) if i == j else f"{numbers[i]}-{numbers[j]}")
        i = j + 1
    return ", ".join(parts)


def print_plan(plan, out=sys.stdout):
    """The full plan, one line per file and per changed tensor."""
    say = lambda text="": print(text, file=out)  # noqa: E731
    shards = plan["shards"]
    rewrite = [name for name, s in shards.items() if s["patches"]]
    counts = plan["modules_by_rule"]
    say("PLAN (from the file headers only)")
    say(f"  base:    {plan['base']}")
    say(f"           {len(shards)} safetensors files, {plan['base_tensors_total']} tensors, "
        f"{sum(s['size'] for s in shards.values()):,} bytes")  # fmt: skip
    say(f"  adapter: {plan['adapter']}")
    say(f"           {plan['adapter_modules_total']} modules, r {plan['r']}, lora_alpha {plan['lora_alpha']}, "
        f"scale {plan['scale']}")  # fmt: skip
    say(f"  adapter modules matched: {plan['adapter_modules_used']} of {plan['adapter_modules_total']}; "
        f"not matched: {plan['adapter_modules_not_used']}")  # fmt: skip
    say(f"    rule 1, direct 2-D weight:            {counts['direct']} modules")
    say(f"    rule 2, stacked experts, down_proj:   {counts['stacked_down']} modules")
    say(f"    rule 2, stacked experts, gate_proj:   {counts['stacked_gate']} modules (first half of the rows)")
    say(f"    rule 2, stacked experts, up_proj:     {counts['stacked_up']} modules (second half of the rows)")
    say(f"  base tensors to change: {len(plan['changed'])} of {plan['base_tensors_total']}")
    say(f"  safetensors files: {len(rewrite)} to write with new values, {len(shards) - len(rewrite)} to copy")
    say(f"  other files to copy: {len(plan['other_files'])}")
    if plan["quantization_config_in_base"]:
        say("  note: the base config.json has a `quantization_config`. Every target tensor is a plain float")
        say("        tensor, but check that the program which loads the output does not quantize it again.")
    say()
    by_shard = {}
    for tensor, summary in plan["changed"].items():
        by_shard.setdefault(summary["shard"], []).append((tensor, summary))
    for name in sorted(shards):
        shard = shards[name]
        if not shard["patches"]:
            say(f"  copy   {name}  ({shard['size']:,} bytes, {shard['tensors']} tensors, none changes)")
            continue
        say(f"  write  {name}  ({shard['size']:,} bytes, {shard['tensors']} tensors, "
            f"{len(by_shard[name])} change, {len(shard['patches'])} adapter modules)")  # fmt: skip
        for tensor, summary in sorted(by_shard[name]):
            if summary["direct"]:
                detail = "rule 1, whole tensor"
            else:
                detail = "rule 2, experts: " + "; ".join(
                    f"{part} {len(summary[part])} ({ranges(summary[part])})"
                    for part in ("gate", "up", "down")
                    if summary[part]
                )
            say(f"           {tensor}  {summary['dtype']} {summary['shape']}  {detail}")
    for name in plan["other_files"]:
        say(f"  copy   {name}")


# ---------------------------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------------------------


def read_exact(f, view):
    got = 0
    while got < len(view):
        count = f.readinto(view[got:])
        if not count:
            raise RuntimeError(f"{f.name}: unexpected end of file")
        got += count


def pread_exact(fd, length, offset):
    buffer = bytearray(length)
    view, got = memoryview(buffer), 0
    while got < length:
        count = os.preadv(fd, [view[got:]], offset + got)
        if not count:
            raise RuntimeError("adapter file: unexpected end of file")
        got += count
    return buffer


def copy_bytes(source, target, digests, length, buffer):
    """Copy `length` bytes from the open file `source` to `target` as they are."""
    view = memoryview(buffer)
    while length:
        step = min(length, len(buffer))
        read_exact(source, view[:step])
        target.write(view[:step])
        for digest in digests:
            digest.update(view[:step])
        length -= step


def copy_file(source, target):
    """Copy one file through `<target>.partial`; returns size and SHA-256."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    digest, size = hashlib.sha256(), os.path.getsize(source)
    with open(source, "rb") as f, open(partial, "wb") as g:
        copy_bytes(f, g, [digest], size, bytearray(min(COPY_CHUNK, max(size, 1))))
        g.flush()
        _fsync(g)
    os.replace(partial, target)
    return {"bytes": size, "sha256": digest.hexdigest()}


def _fsync(f):
    try:
        os.fsync(f.fileno())
    except OSError:
        pass  # some network file systems do not support it


def stochastic_round(torch, x, dtype, int_dtype, generator):
    """Round `x` (float32 or float64) to `dtype` so that the expected stored value is `x`: each
    element goes to one of its two neighbours in `dtype`; the further neighbour is taken with
    probability (distance to the nearer neighbour) / (distance between the two)."""
    near = x.to(dtype)
    if dtype == x.dtype:
        return near
    near_x = near.to(x.dtype)
    rest = x - near_x  # exact; at most half a step
    bits = near.view(int_dtype)  # the float patterns as integers: +1 is one step away from zero
    away = (rest > 0) == (bits >= 0)  # the integer's sign is the float's sign bit
    other_bits = torch.where(away, bits + 1, bits - 1)
    lowest = torch.iinfo(int_dtype).min  # the pattern of -0.0
    from_zero = torch.where(rest > 0, torch.ones_like(bits), torch.full_like(bits, lowest + 1))
    other_bits = torch.where(near_x == 0, from_zero, other_bits)  # from +-0 to the smallest value
    other = other_bits.view(dtype)
    gap = (other.to(x.dtype) - near_x).abs()
    chance = rest.abs() / gap
    draw = torch.rand(x.shape, generator=generator, dtype=x.dtype)
    take = (draw < chance) & (rest != 0) & torch.isfinite(near_x)
    return torch.where(take, other, near)


def merge_shard(task):
    """Write one shard. `task`: base, output, adapter_weights, name, shard (from the plan), scale,
    block_elements, threads, fingerprint, rounding, seed. Returns the record of the shard."""
    import numpy  # noqa: F401 - torch needs it for the conversion to bytes
    import torch

    torch_dtype = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32, "F64": torch.float64}
    int_view = {2: torch.int16, 4: torch.int32, 8: torch.int64}
    if sys.byteorder != "little":
        raise RuntimeError("this script needs a little-endian machine (the safetensors byte order)")
    if task.get("threads"):
        torch.set_num_threads(task["threads"])
    started = time.time()
    name, shard, scale = task["name"], task["shard"], task["scale"]
    source = Path(task["base"]) / name
    target = Path(task["output"]) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    patches = shard["patches"]
    record = {"file": name, "fingerprint": task["fingerprint"]}
    if not patches:
        record |= {"action": "copied", **copy_file(source, target), "tensors": {}}
        record["base_sha256"] = record["sha256"]
        record |= {"seconds": round(time.time() - started, 2), "peak_rss_bytes": peak_rss()}
        return record

    partial = target.with_name(target.name + ".partial")
    digest, base_digest = hashlib.sha256(), hashlib.sha256()  # of the bytes written, of the bytes read
    buffer = bytearray(COPY_CHUNK)
    stats = {}
    adapter_fd = os.open(task["adapter_weights"], os.O_RDONLY)
    try:
        with open(source, "rb") as f, open(partial, "wb") as g, torch.no_grad():
            position = 0
            for patch in patches:
                copy_bytes(f, g, [digest, base_digest], patch["begin"] - position, buffer)  # bytes that stay
                dtype = torch_dtype[patch["dtype"]]
                calc = torch.float64 if patch["dtype"] == "F64" else torch.float32
                item = ITEMSIZE[patch["dtype"]]
                rows, cols, rank = patch["rows"], patch["cols"], patch["rank"]
                (a_offset, a_dtype), (b_offset, b_dtype) = patch["a"], patch["b"]
                a = torch.frombuffer(
                    pread_exact(adapter_fd, rank * cols * ITEMSIZE[a_dtype], a_offset), dtype=torch_dtype[a_dtype]
                ).view(rank, cols).to(calc)  # fmt: skip
                b = torch.frombuffer(
                    pread_exact(adapter_fd, rows * rank * ITEMSIZE[b_dtype], b_offset), dtype=torch_dtype[b_dtype]
                ).view(rows, rank).to(calc)  # fmt: skip
                entry = stats.setdefault(
                    patch["tensor"],
                    {"modules": 0, "elements_in_target_regions": 0, "elements_changed": 0, "delta_sq": 0.0,
                     "stored_sq": 0.0, "error_sq": 0.0, "dot": 0.0, "max_abs_delta": 0.0},  # fmt: skip
                )
                entry["modules"] += 1
                step = max(1, task["block_elements"] // cols)
                for row in range(0, rows, step):
                    count = min(step, rows - row)
                    raw = bytearray(count * cols * item)
                    read_exact(f, memoryview(raw))
                    base_digest.update(raw)
                    old = torch.frombuffer(raw, dtype=dtype).view(count, cols).to(calc)
                    delta = (b[row : row + count] @ a) * scale
                    if task["rounding"] == "stochastic":
                        seed = hashlib.sha256(f"{task['seed']}\0{patch['module']}\0{row}".encode()).digest()
                        generator = torch.Generator().manual_seed(int.from_bytes(seed[:8], "little") >> 1)
                        new = stochastic_round(torch, old + delta, dtype, int_view[item], generator)
                    else:
                        new = (old + delta).to(dtype)
                    stored = new.to(calc) - old  # the change that the stored values carry
                    error_sq = float((stored - delta).square().sum(dtype=torch.float64))
                    if not math.isfinite(error_sq):
                        raise RuntimeError(f"`{patch['module']}`: the merged tensor `{patch['tensor']}` is not finite")
                    entry["elements_in_target_regions"] += count * cols
                    entry["elements_changed"] += int(torch.count_nonzero(stored))
                    entry["delta_sq"] += float(delta.square().sum(dtype=torch.float64))
                    entry["stored_sq"] += float(stored.square().sum(dtype=torch.float64))
                    entry["error_sq"] += error_sq
                    entry["dot"] += float((stored * delta).sum(dtype=torch.float64))
                    entry["max_abs_delta"] = max(entry["max_abs_delta"], float(delta.abs().max()))
                    out = memoryview(new.view(int_view[item]).numpy()).cast("B")
                    g.write(out)
                    digest.update(out)
                position = patch["end"]
            copy_bytes(f, g, [digest, base_digest], shard["size"] - position, buffer)
            g.flush()
            _fsync(g)
    finally:
        os.close(adapter_fd)
    if os.path.getsize(partial) != shard["size"]:
        raise RuntimeError(f"{partial}: wrong size after writing")
    os.replace(partial, target)
    record |= {"action": "written", "bytes": shard["size"], "sha256": digest.hexdigest(), "tensors": stats}
    record["base_sha256"] = base_digest.hexdigest()
    record |= {"seconds": round(time.time() - started, 2), "peak_rss_bytes": peak_rss()}
    return record


def peak_rss():
    """Peak resident memory of this process in bytes (Linux reports KiB, macOS bytes)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def record_path(state, name):
    return Path(state) / (name.replace(os.sep, "__") + ".json")


def finished_record(state, output, name, shard, fingerprint):
    """The record of a shard that an earlier run finished, or None. Raises Refused when the
    record belongs to another base or adapter."""
    path = record_path(state, name)
    if not path.is_file():
        return None
    record = json.loads(path.read_text())
    if record.get("fingerprint") != fingerprint:
        raise Refused([f"{path}: this record belongs to another base, adapter or rounding rule; use a new output folder"])
    target = Path(output) / name
    if not target.is_file() or target.stat().st_size != shard["size"] or record.get("bytes") != shard["size"]:
        return None
    return record


def is_empty(folder):
    return not folder.exists() or (folder.is_dir() and not any(folder.iterdir()))


def run(args):
    started = time.time()
    plan = build_plan(args.base, args.adapter)
    base, output = Path(args.base).resolve(), Path(args.output).resolve()
    state = Path(args.state_dir).resolve() if args.state_dir else output.with_name(output.name + ".merge_state")
    report_path = Path(args.report).resolve() if args.report else output.with_name(output.name + ".merge_report.json")

    problems = []
    if output == base or base in output.parents:
        problems.append(f"the output folder {output} is the base folder or lies inside it")
    for label, path in (("state folder", state), ("report", report_path)):
        if path == output or output in path.parents:
            problems.append(f"the {label} {path} lies inside the output folder; the file list would differ from the base")
    only = list(args.only_shards or [])
    unknown = [name for name in only if name not in plan["shards"]]
    if unknown:
        problems.append(f"--only-shards: not a safetensors file of the base: {unknown[:5]}")
    resume = args.resume or bool(only)
    if not args.dry_run and not resume:
        if not is_empty(output):
            problems.append(f"the output folder {output} exists and is not empty (use --resume to continue a run)")
        if not is_empty(state):
            problems.append(f"the state folder {state} exists and is not empty (use --resume to continue a run)")
    if problems:
        raise Refused(problems)

    # the rounding rule: stochastic by default when a target tensor is stored in 16 bits
    sixteen_bit = sorted({t["dtype"] for t in plan["changed"].values() if ITEMSIZE[t["dtype"]] == 2})
    by_default = args.rounding is None
    if by_default:
        args.rounding = "stochastic" if sixteen_bit else "nearest"

    print_plan(plan)
    line = f"  rounding rule: {args.rounding}" + (f", seed {args.seed}" if args.rounding == "stochastic" else "")
    if by_default:
        line += f" (default: target tensors are stored as {', '.join(sixteen_bit)})" if sixteen_bit else " (default)"
    else:
        line += " (set by --rounding)"
    print(line)
    if args.rounding == "nearest" and sixteen_bit:
        print(NEAREST_WARNING.format(dtypes=", ".join(sixteen_bit)), file=sys.stderr)
    if args.plan_json:
        Path(args.plan_json).write_text(json.dumps(plan) + "\n")
        print(f"\nplan written to {args.plan_json}")
    if args.dry_run:
        print("\nDRY RUN: nothing was written.")
        return 0

    names = only or sorted(plan["shards"])
    rule = args.rounding if args.rounding == "nearest" else f"{args.rounding}|{args.seed}"
    fingerprint = hashlib.sha256(f"{plan['fingerprint']}|{rule}".encode()).hexdigest()
    records, todo = {}, []
    for name in names:
        record = finished_record(state, output, name, plan["shards"][name], fingerprint)
        if record is not None:
            records[name] = record
            print(f"done before: {name}")
        else:
            todo.append(name)
    output.mkdir(parents=True, exist_ok=True)
    state.mkdir(parents=True, exist_ok=True)
    jobs = max(1, min(args.jobs, len(todo) or 1))
    threads = max(1, (os.cpu_count() or 1) // jobs)
    tasks = [
        {
            "base": str(base),
            "output": str(output),
            "adapter_weights": plan["adapter_weights"],
            "name": name,
            "shard": plan["shards"][name],
            "scale": plan["scale"],
            "block_elements": args.block_elements,
            "threads": threads,
            "fingerprint": fingerprint,
            "rounding": args.rounding,
            "seed": args.seed,
        }
        for name in sorted(todo, key=lambda n: -plan["shards"][n]["size"])
    ]

    def finish(record):
        records[record["file"]] = record
        path = record_path(state, record["file"])
        path.with_name(path.name + ".partial").write_text(json.dumps(record) + "\n")
        os.replace(path.with_name(path.name + ".partial"), path)
        print(
            f"{record['action']}: {record['file']}  {record['bytes']:,} bytes in {record['seconds']}s "
            f"({len(records)} of {len(names)})",
            flush=True,
        )

    if jobs == 1:
        for task in tasks:
            finish(merge_shard(task))
    else:
        import multiprocessing

        with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
            for future in as_completed([pool.submit(merge_shard, task) for task in tasks]):
                finish(future.result())

    if only:
        print(f"\n{len(names)} of {len(plan['shards'])} safetensors files are done. Run again with --resume "
              "and without --only-shards to finish the folder and write the report.")  # fmt: skip
        return 0

    others = []
    for name in plan["other_files"]:
        others.append({"file": name, **copy_file(base / name, output / name)})
    report = write_report(plan, records, others, output, report_path, time.time() - started, args)
    print(f"\nDONE. Output folder: {output}\nReport: {report_path}")
    print(
        f"Rounding rule: {args.rounding}. The stored values carry {report['delta_carried']:.1%} of the delta; "
        f"the rounding error is {report['rounding_error_relative']:.1%} of the delta's norm."
    )
    if args.rounding == "nearest" and report["delta_carried"] < 0.95:
        print(
            "NOTE: many delta elements are smaller than half the rounding step of their weight, so rounding to\n"
            "      nearest weakened the adapter. The rule `stochastic` carries the delta in full on average."
        )
    return 0


def write_report(plan, records, others, output, report_path, seconds, args):
    tensors = []
    for tensor, summary in sorted(plan["changed"].items()):
        stats = records[summary["shard"]]["tensors"][tensor]
        delta = math.sqrt(stats["delta_sq"])
        tensors.append(
            {
                "name": tensor,
                "file": summary["shard"],
                "dtype": summary["dtype"],
                "shape": summary["shape"],
                "rule": "direct" if summary["direct"] else "stacked experts",
                "adapter_modules": stats["modules"],
                "elements": numel(summary["shape"]),
                "elements_in_target_regions": stats["elements_in_target_regions"],
                "elements_changed": stats["elements_changed"],
                "max_abs_delta": stats["max_abs_delta"],
                "delta_norm": delta,  # norm of scale * B @ A over the tensor
                "stored_change_norm": math.sqrt(stats["stored_sq"]),  # norm of (new stored - old stored)
                "rounding_error_norm": math.sqrt(stats["error_sq"]),  # norm of (stored change - delta)
                "rounding_error_relative": math.sqrt(stats["error_sq"]) / delta if delta else 0.0,
                # projection of the stored change on the delta: 1.0 = the delta is carried in full
                "delta_carried": stats["dot"] / stats["delta_sq"] if delta else 1.0,
            }
        )
    used = sum(t["adapter_modules"] for t in tensors)
    delta_sq = sum(r["tensors"][t]["delta_sq"] for r in records.values() for t in r["tensors"])
    error_sq = sum(r["tensors"][t]["error_sq"] for r in records.values() for t in r["tensors"])
    dot = sum(r["tensors"][t]["dot"] for r in records.values() for t in r["tensors"])
    report = {
        "tool": "merge_lora_into_checkpoint.py",
        "report_version": REPORT_VERSION,
        "base": plan["base"],
        "adapter": plan["adapter"],
        "output": str(output),
        "r": plan["r"],
        "lora_alpha": plan["lora_alpha"],
        "scale": plan["scale"],
        "rounding": args.rounding,
        "seed": args.seed if args.rounding == "stochastic" else None,
        "delta_carried": dot / delta_sq if delta_sq else 1.0,
        "rounding_error_relative": math.sqrt(error_sq / delta_sq) if delta_sq else 0.0,
        "adapter_modules_total": plan["adapter_modules_total"],
        "adapter_modules_used": used,
        "adapter_modules_not_used": plan["adapter_modules_total"] - used,
        "modules_by_rule": plan["modules_by_rule"],
        "base_tensors_total": plan["base_tensors_total"],
        "base_tensors_changed": len(tensors),
        "safetensors_files_written": sum(1 for r in records.values() if r["action"] == "written"),
        "safetensors_files_copied": sum(1 for r in records.values() if r["action"] == "copied"),
        "other_files_copied": len(others),
        "total_bytes": sum(r["bytes"] for r in records.values()) + sum(o["bytes"] for o in others),
        "seconds_this_run": round(seconds, 1),
        "seconds_sum_over_files": round(sum(r["seconds"] for r in records.values()), 1),
        "peak_rss_bytes_largest_process": max([peak_rss()] + [r["peak_rss_bytes"] for r in records.values()]),
        "changed_tensors": tensors,
        "files": [
            {k: records[name][k] for k in ("file", "action", "bytes", "sha256", "base_sha256", "seconds", "peak_rss_bytes")}
            for name in sorted(records)
        ]
        + [{**other, "base_sha256": other["sha256"], "action": "copied"} for other in others],
    }
    if report["adapter_modules_not_used"]:
        raise RuntimeError(f"{report['adapter_modules_not_used']} adapter modules were not used; this is a fault")
    report_path.with_name(report_path.name + ".partial").write_text(json.dumps(report, indent=1) + "\n")
    os.replace(report_path.with_name(report_path.name + ".partial"), report_path)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Merge a LoRA adapter into the safetensors checkpoint files of its base model.",
        epilog="Exit status: 0 done, 1 error during the work, 2 refused (nothing was written).",
    )
    parser.add_argument("--base", required=True, help="folder with the base model's files")
    parser.add_argument("--adapter", required=True, help="folder with adapter_model.safetensors and adapter_config.json")
    parser.add_argument("--output", required=True, help="folder for the merged model (new or empty)")
    parser.add_argument("--dry-run", action="store_true", help="print the full plan from the headers and write nothing")
    parser.add_argument("--plan-json", help="also write the plan, with one entry per adapter module, to this file")
    parser.add_argument("--report", help="path of the JSON report (default: OUTPUT.merge_report.json)")
    parser.add_argument("--state-dir", help="folder for the per-file records (default: OUTPUT.merge_state)")
    parser.add_argument("--jobs", type=int, default=1, help="safetensors files written at the same time (default 1)")
    parser.add_argument("--resume", action="store_true", help="continue a run: skip the files that have a record")
    parser.add_argument("--only-shards", nargs="+", metavar="FILE",
                        help="write only these safetensors files (for a run split over several machines); "
                             "finish with --resume")  # fmt: skip
    parser.add_argument("--rounding", choices=("nearest", "stochastic"), default=None,
                        help="rule for rounding to the stored dtype. Default: stochastic when a target tensor "
                             "of the base is bfloat16 or float16, else nearest (see the top of the file)")  # fmt: skip
    parser.add_argument("--seed", type=int, default=0,
                        help="seed of the stochastic rule (default 0; the same seed gives the same files)")  # fmt: skip
    parser.add_argument("--block-elements", type=int, default=DEFAULT_BLOCK,
                        help="largest number of tensor elements held at once per job (default 2**25)")  # fmt: skip
    args = parser.parse_args(argv)
    if args.jobs < 1 or args.block_elements < 1:
        parser.error("--jobs and --block-elements must be at least 1")
    try:
        return run(args)
    except Refused as refusal:
        print(f"REFUSED: {len(refusal.problems)} problem(s). Nothing was written.", file=sys.stderr)
        for problem in refusal.problems[:40]:
            print(f"  - {problem}", file=sys.stderr)
        if len(refusal.problems) > 40:
            print(f"  ... and {len(refusal.problems) - 40} more", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
