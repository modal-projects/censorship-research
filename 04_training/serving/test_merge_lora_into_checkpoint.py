#!/usr/bin/env python3
"""CPU test of merge_lora_into_checkpoint.py on a tiny synthetic mixture-of-experts model.

Needs torch, numpy and the `safetensors` package (the test writes its files and reads the merged
files with that package, so the script's own reader and writer are checked against it).

    python3 test_merge_lora_into_checkpoint.py          # or: python3 -m pytest test_merge_lora_into_checkpoint.py

The tiny model has the tensor names and the two stacked forms of the public Qwen3.5 mixture-of-
experts checkpoints: per layer `mlp.experts.gate_up_proj` [experts, 2 * mid, hidden] and
`mlp.experts.down_proj` [experts, hidden, mid], a shared expert with three direct 2-D weights,
attention projections in some layers, and `lm_head`. The LoRA adapter names every expert one by
one (`mlp.experts.<i>.gate_proj`, `up_proj`, `down_proj`).

What it checks:
1. Every merged tensor equals an independent, straightforward computation (float64, one module at
   a time, explicit slices), rounded to the stored dtype. Tensors without an adapter module are
   byte-identical.
2. A forward pass of one mixture-of-experts layer, written like the public model class
   (`gate, up = linear(x, gate_up_proj[i]).chunk(2, dim=-1)`), with the MERGED weights equals a
   forward pass with the BASE weights plus LoRA applied at run time in separate gate, up and down
   linears per expert. A reference with gate and up swapped does not match.
3. The files: header bytes equal, a file without a target tensor is byte-identical, the other
   files are copied, the file list equals the base folder's, the `safetensors` package loads
   every merged file.
4. `--dry-run` writes nothing; the prefix `base_model.model.` gives the same bytes; `--jobs 2`
   and a split run (`--only-shards`, then `--resume`) give the same bytes.
5. Every refusal: exit status 2 and no output folder.
6. Rounding to bfloat16 is round to nearest, ties to even (against an integer computation).
7. The stochastic rule: every stored value is one of the two neighbours of the exact sum, the
   mean error is zero within its statistical spread, the same seed gives the same bytes. On a
   case where the delta is a quarter of the rounding step, rounding to nearest carries only a part
   of the delta and the stochastic rule carries all of it; the reports say so.
8. The default rule: stochastic with seed 0 for a bfloat16 or float16 base (two runs give the same
   bytes, equal to `--rounding stochastic --seed 0`), nearest for a float32 base (where both rules
   give the same bytes). `--rounding nearest` on a 16-bit base prints the warning, also in a dry
   run; on a float32 base it does not.
"""

import hashlib
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "merge_lora_into_checkpoint.py"
sys.path.insert(0, str(HERE))
import merge_lora_into_checkpoint as merge  # noqa: E402

LAYERS, EXPERTS, HIDDEN, MID, VOCAB, RANK, ALPHA = 3, 4, 24, 10, 50, 3, 7.5
ATTENTION_LAYERS = (0, 2)
SCALE = ALPHA / RANK  # 2.5
P = "model.language_model.layers"


def make_base(folder: Path, dtype, seed=0):
    """Three weight files (the third has no target tensor), an index and other files."""
    g = torch.Generator().manual_seed(seed)
    rand = lambda *shape: (torch.randn(*shape, generator=g) * 0.05).to(dtype)  # noqa: E731
    files = [{}, {}, {}]
    files[0]["model.language_model.embed_tokens.weight"] = rand(VOCAB, HIDDEN)
    files[1]["lm_head.weight"] = rand(VOCAB, HIDDEN)
    for layer in range(LAYERS):
        f = files[layer % 2]
        f[f"{P}.{layer}.input_layernorm.weight"] = torch.ones(HIDDEN, dtype=torch.float32)  # another dtype
        if layer in ATTENTION_LAYERS:
            for name, shape in (("q_proj", (2 * HIDDEN, HIDDEN)), ("k_proj", (8, HIDDEN)),
                                ("v_proj", (8, HIDDEN)), ("o_proj", (HIDDEN, 2 * HIDDEN))):  # fmt: skip
                f[f"{P}.{layer}.self_attn.{name}.weight"] = rand(*shape)
        f[f"{P}.{layer}.mlp.gate.weight"] = rand(EXPERTS, HIDDEN)
        f[f"{P}.{layer}.mlp.experts.gate_up_proj"] = rand(EXPERTS, 2 * MID, HIDDEN)
        f[f"{P}.{layer}.mlp.experts.down_proj"] = rand(EXPERTS, HIDDEN, MID)
        for name, shape in (("gate_proj", (MID, HIDDEN)), ("up_proj", (MID, HIDDEN)), ("down_proj", (HIDDEN, MID))):
            f[f"{P}.{layer}.mlp.shared_expert.{name}.weight"] = rand(*shape)
        f[f"{P}.{layer}.mlp.shared_expert_gate.weight"] = rand(1, HIDDEN)
    files[2]["model.visual.blocks.0.attn.qkv.weight"] = rand(12, 6)
    files[2]["model.visual.blocks.0.norm.weight"] = rand(6)
    folder.mkdir(parents=True)
    index = {"metadata": {}, "weight_map": {}}
    for number, tensors in enumerate(files, 1):
        name = f"model-{number:05d}-of-00003.safetensors"
        save_file(tensors, str(folder / name), metadata={"format": "pt"})
        index["weight_map"] |= {key: name for key in tensors}
    (folder / "model.safetensors.index.json").write_text(json.dumps(index))
    (folder / "config.json").write_text(json.dumps({"model_type": "tiny_moe", "num_experts": EXPERTS}))
    (folder / "tokenizer.json").write_text('{"tiny": true}')
    (folder / "extra").mkdir()
    (folder / "extra" / "notes.txt").write_text("a file in a folder\n")
    (folder / ".cache").mkdir()
    (folder / ".cache" / "download.lock").write_text("not part of the model\n")
    merged = {}
    for tensors in files:
        merged |= tensors
    return merged


def adapter_shapes():
    """module -> (out, in) for every adapter module. One expert has no up_proj module (partial
    cover), layer 1 has no attention."""
    shapes = {"lm_head": (VOCAB, HIDDEN)}
    for layer in range(LAYERS):
        if layer in ATTENTION_LAYERS:
            shapes[f"{P}.{layer}.self_attn.q_proj"] = (2 * HIDDEN, HIDDEN)
            shapes[f"{P}.{layer}.self_attn.k_proj"] = (8, HIDDEN)
            shapes[f"{P}.{layer}.self_attn.v_proj"] = (8, HIDDEN)
            shapes[f"{P}.{layer}.self_attn.o_proj"] = (HIDDEN, 2 * HIDDEN)
        for name, shape in (("gate_proj", (MID, HIDDEN)), ("up_proj", (MID, HIDDEN)), ("down_proj", (HIDDEN, MID))):
            shapes[f"{P}.{layer}.mlp.shared_expert.{name}"] = shape
            for expert in range(EXPERTS):
                if (layer, expert, name) == (1, 2, "up_proj"):
                    continue
                shapes[f"{P}.{layer}.mlp.experts.{expert}.{name}"] = shape
    return shapes


def make_adapter(folder: Path, dtype, prefix="", seed=1, config_extra=None, edit=None):
    g = torch.Generator().manual_seed(seed)
    tensors = {}
    for module, (out, inp) in adapter_shapes().items():
        tensors[f"{prefix}{module}.lora_A.weight"] = (torch.randn(RANK, inp, generator=g) * 0.2).to(dtype)
        tensors[f"{prefix}{module}.lora_B.weight"] = (torch.randn(out, RANK, generator=g) * 0.05).to(dtype)
    if edit:
        edit(tensors)
    folder.mkdir(parents=True)
    save_file(tensors, str(folder / "adapter_model.safetensors"))
    config = {"peft_type": "LORA", "r": RANK, "lora_alpha": ALPHA, "bias": "none", "lora_dropout": 0.0,
              "target_modules": sorted(adapter_shapes())}  # fmt: skip
    config |= config_extra or {}
    (folder / "adapter_config.json").write_text(json.dumps(config))
    return {key[len(prefix):]: value for key, value in tensors.items()}


def load_folder(folder: Path):
    out = {}
    for path in sorted(folder.glob("*.safetensors")):
        with safe_open(str(path), framework="pt") as f:
            for key in f.keys():
                out[key] = f.get_tensor(key)
    return out


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_list(folder: Path, skip=(".cache",)):
    return sorted(
        str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file() and not set(p.parts) & set(skip)
    )


def run_cli(*args, expect=0):
    done = subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True)
    assert done.returncode == expect, f"exit {done.returncode}, expected {expect}\n{done.stdout}\n{done.stderr}"
    return done


def expected_tensors(base, lora):
    """The independent computation: float64, one module at a time, explicit slices."""
    exact = {name: tensor.double().clone() for name, tensor in base.items()}
    touched = set()
    for module in adapter_shapes():
        delta = SCALE * (lora[f"{module}.lora_B.weight"].double() @ lora[f"{module}.lora_A.weight"].double())
        parts = module.split(".")
        if len(parts) >= 3 and parts[-3] == "experts" and parts[-2].isdigit():
            expert, kind = int(parts[-2]), parts[-1]
            parent = ".".join(parts[:-2])
            if kind == "down_proj":
                name = f"{parent}.down_proj"
                exact[name][expert] += delta
            else:
                name = f"{parent}.gate_up_proj"
                if kind == "gate_proj":
                    exact[name][expert, :MID, :] += delta  # first half of the rows
                else:
                    exact[name][expert, MID:, :] += delta  # second half of the rows
        else:
            name = f"{module}.weight"
            exact[name] += delta
        touched.add(name)
    return exact, touched


def spacing(exact, dtype):
    """Distance between neighbouring values of `dtype` around each element of `exact`."""
    bits, smallest = {torch.bfloat16: (8, -133), torch.float16: (11, -24), torch.float32: (24, -149)}[dtype]
    _, exponent = torch.frexp(exact)
    return torch.ldexp(torch.ones_like(exact), torch.clamp(exponent - bits, min=smallest))


# ---------------------------------------------------------------------------------------------
# 1 and 3: tensors and files
# ---------------------------------------------------------------------------------------------


def check_merge(dtype, tmp: Path, label: str, rounding: str = "nearest"):
    """`rounding`: "nearest" (the option is given) or "default" (no option)."""
    base_dir, adapter_dir, out_dir = tmp / f"{label}-base", tmp / f"{label}-adapter", tmp / f"{label}-out"
    base = make_base(base_dir, dtype)
    lora = make_adapter(adapter_dir, dtype)
    option = () if rounding == "default" else ("--rounding", "nearest")
    done = run_cli("--base", base_dir, "--adapter", adapter_dir, "--output", out_dir, *option)
    assert "DONE" in done.stdout
    sixteen_bit = dtype in (torch.bfloat16, torch.float16)
    rule = "stochastic" if rounding == "default" and sixteen_bit else "nearest"
    stored_as = {torch.bfloat16: "BF16", torch.float16: "F16"}.get(dtype)
    if rounding == "default":
        expected = f"rounding rule: stochastic, seed 0 (default: target tensors are stored as {stored_as})"
        assert (expected if sixteen_bit else "rounding rule: nearest (default)") in done.stdout, done.stdout[-600:]
    else:
        assert "rounding rule: nearest (set by --rounding)" in done.stdout
    warned = "WARNING: --rounding nearest on a base stored in a 16-bit float type" in done.stderr
    assert warned == (rule == "nearest" and sixteen_bit), done.stderr
    if warned:
        assert "carried 81% of the" in done.stderr and "85% of the adapter's effect" in done.stderr
    merged = load_folder(out_dir)  # the safetensors package reads every merged file
    exact, touched = expected_tensors(base, lora)

    assert set(merged) == set(base)
    worst = 0.0
    for name, tensor in base.items():
        assert merged[name].dtype == tensor.dtype and merged[name].shape == tensor.shape, name
        if name not in touched:
            assert torch.equal(merged[name], tensor), f"{name} changed without an adapter module"
            continue
        assert not torch.equal(merged[name], tensor), f"{name} did not change"
        error = (merged[name].double() - exact[name]).abs()
        if tensor.dtype == torch.float32:
            # the script computes in float32, so the stored value carries float32 rounding only
            assert torch.allclose(merged[name].double(), exact[name], rtol=1e-5, atol=1e-7), name
            continue
        # A value rounded to nearest is at most half a step from the exact value; a value of the
        # stochastic rule at most one step (it is one of the two neighbours). The script computes
        # in float32; that adds at most a few float32 rounding errors of the two terms.
        base64 = tensor.double()
        float32_error = 8 * 2.0**-24 * (base64.abs() + (exact[name] - base64).abs())
        steps = 0.5 if rule == "nearest" else 1.0
        limit = steps * spacing(exact[name], tensor.dtype) + float32_error
        assert bool((error <= limit).all()), f"{name}: off by more than {steps} step of {tensor.dtype}"
        worst = max(worst, float((error / spacing(exact[name], tensor.dtype)).max()))
        if rule == "nearest":  # the plain float32 formula gives the same stored values
            plain = (tensor.float() + (exact[name] - tensor.double()).float()).to(tensor.dtype)
            assert float((plain != merged[name]).float().mean()) < 1e-3, name
    # the expert without an up_proj module keeps its up rows; its gate rows change
    name = f"{P}.1.mlp.experts.gate_up_proj"
    assert torch.equal(merged[name][2, MID:], base[name][2, MID:])
    assert not torch.equal(merged[name][2, :MID], base[name][2, :MID])

    # files
    assert file_list(out_dir) == file_list(base_dir), "file list differs from the base folder"
    for path in sorted(base_dir.glob("*.safetensors")):
        raw, new = path.read_bytes(), (out_dir / path.name).read_bytes()
        length = 8 + struct.unpack("<Q", raw[:8])[0]
        assert raw[:length] == new[:length], f"{path.name}: header bytes differ"
        assert len(raw) == len(new)
    assert sha(base_dir / "model-00003-of-00003.safetensors") == sha(out_dir / "model-00003-of-00003.safetensors")
    for name in ("config.json", "tokenizer.json", "model.safetensors.index.json", "extra/notes.txt"):
        assert sha(base_dir / name) == sha(out_dir / name), name
    assert not (out_dir / ".cache").exists()

    report = json.loads((tmp / f"{label}-out.merge_report.json").read_text())
    modules = len(adapter_shapes())
    assert report["scale"] == SCALE and report["r"] == RANK
    assert report["rounding"] == rule and report["seed"] == (0 if rule == "stochastic" else None)
    assert report["adapter_modules_total"] == report["adapter_modules_used"] == modules
    assert report["adapter_modules_not_used"] == 0
    assert report["modules_by_rule"] == {
        "direct": 1 + 4 * len(ATTENTION_LAYERS) + 3 * LAYERS,
        "stacked_down": LAYERS * EXPERTS,
        "stacked_gate": LAYERS * EXPERTS,
        "stacked_up": LAYERS * EXPERTS - 1,
    }
    assert {t["name"] for t in report["changed_tensors"]} == touched
    assert report["safetensors_files_written"] == 2 and report["safetensors_files_copied"] == 1
    for entry in report["files"]:
        assert sha(out_dir / entry["file"]) == entry["sha256"], entry["file"]
        assert (out_dir / entry["file"]).stat().st_size == entry["bytes"]
    for entry in report["changed_tensors"]:
        norm = float((exact[entry["name"]] - base[entry["name"]].double()).norm())
        assert abs(entry["delta_norm"] - norm) <= 1e-4 * norm, entry["name"]
        stored = float((merged[entry["name"]].double() - base[entry["name"]].double()).norm())
        assert abs(entry["stored_change_norm"] - stored) <= 1e-4 * stored + 1e-12, entry["name"]
    print(f"  {label}, rule {rule}{' (by default)' if rounding == 'default' else ''}: {len(touched)} tensors changed, "
          f"{len(base) - len(touched)} byte-identical; largest error {worst:.3f} of one step "
          f"(limit {0.5 if rule == 'nearest' else 1.0})")  # fmt: skip
    return base_dir, adapter_dir, out_dir


def test_merge_bf16(tmp=None):
    with tempfile.TemporaryDirectory() as folder:
        check_merge(torch.bfloat16, Path(tmp or folder), "bf16")
        check_merge(torch.bfloat16, Path(tmp or folder), "bf16-default", rounding="default")


def test_merge_f32(tmp=None):
    """A float32 base: the default is nearest, no warning, and both rules give the same bytes."""
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(tmp or folder)
        base_dir, adapter_dir, out_dir = check_merge(torch.float32, tmp, "f32", rounding="default")
        hashes = {p.name: sha(p) for p in sorted(out_dir.glob("*.safetensors"))}
        for rule in ("nearest", "stochastic"):
            done = run_cli("--base", base_dir, "--adapter", adapter_dir, "--output", tmp / rule, "--rounding", rule)
            assert "WARNING" not in done.stderr and "NOTE:" not in done.stdout
            assert {p.name: sha(p) for p in sorted((tmp / rule).glob("*.safetensors"))} == hashes, rule
        dry = run_cli("--base", base_dir, "--adapter", adapter_dir, "--output", tmp / "dry", "--rounding", "nearest", "--dry-run")
        assert "WARNING" not in dry.stderr


def test_merge_f16():
    with tempfile.TemporaryDirectory() as folder:
        check_merge(torch.float16, Path(folder), "f16")
        check_merge(torch.float16, Path(folder), "f16-default", rounding="default")


def test_small_blocks_same_bytes():
    """Blocks of a few rows (the path a very large tensor takes) give the same tensors."""
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        base_dir, adapter_dir, out_dir = check_merge(torch.bfloat16, tmp, "blocks")
        run_cli("--base", base_dir, "--adapter", adapter_dir, "--output", tmp / "small", "--block-elements", 50,
                "--rounding", "nearest")  # fmt: skip
        first, second = load_folder(out_dir), load_folder(tmp / "small")
        differ = sum(int((first[k] != second[k]).sum()) for k in first)
        total = sum(first[k].numel() for k in first)
        assert differ <= 1e-3 * total, f"{differ} of {total} elements differ between block sizes"


# ---------------------------------------------------------------------------------------------
# 2: forward pass
# ---------------------------------------------------------------------------------------------


def moe_forward_stacked(x, w, layer, top_k=2):
    """One mixture-of-experts layer, written like the public model class: stacked tensors,
    `gate, up = linear(x, gate_up_proj[i]).chunk(2, dim=-1)`."""
    p = f"{P}.{layer}.mlp"
    logits = F.linear(x, w[f"{p}.gate.weight"])
    weights, index = torch.topk(torch.softmax(logits, dim=-1), top_k, dim=-1)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    out = torch.zeros_like(x)
    for expert in range(w[f"{p}.experts.gate_up_proj"].shape[0]):
        position, slot = torch.where(index == expert)
        if position.numel() == 0:
            continue
        gate, up = F.linear(x[position], w[f"{p}.experts.gate_up_proj"][expert]).chunk(2, dim=-1)
        hidden = F.linear(F.silu(gate) * up, w[f"{p}.experts.down_proj"][expert])
        out.index_add_(0, position, hidden * weights[position, slot, None])
    shared = F.linear(
        F.silu(F.linear(x, w[f"{p}.shared_expert.gate_proj.weight"])) * F.linear(x, w[f"{p}.shared_expert.up_proj.weight"]),
        w[f"{p}.shared_expert.down_proj.weight"],
    )
    return out + torch.sigmoid(F.linear(x, w[f"{p}.shared_expert_gate.weight"])) * shared


def moe_forward_lora(x, w, lora, layer, top_k=2, swap=False):
    """The reference: BASE weights, one gate, up and down linear per expert, and LoRA added at
    run time to the output of each linear (`y = W x + scale * B (A x)`)."""
    p = f"{P}.{layer}.mlp"

    def linear(h, weight, module):
        y = F.linear(h, weight)
        if f"{module}.lora_A.weight" in lora:
            y = y + SCALE * F.linear(F.linear(h, lora[f"{module}.lora_A.weight"]), lora[f"{module}.lora_B.weight"])
        return y

    logits = F.linear(x, w[f"{p}.gate.weight"])
    weights, index = torch.topk(torch.softmax(logits, dim=-1), top_k, dim=-1)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    out = torch.zeros_like(x)
    gate_name, up_name = ("up_proj", "gate_proj") if swap else ("gate_proj", "up_proj")
    for expert in range(EXPERTS):
        position, slot = torch.where(index == expert)
        if position.numel() == 0:
            continue
        w_gate = w[f"{p}.experts.gate_up_proj"][expert, :MID]  # base weights of this expert
        w_up = w[f"{p}.experts.gate_up_proj"][expert, MID:]
        w_down = w[f"{p}.experts.down_proj"][expert]
        h = x[position]
        gate = linear(h, w_gate, f"{p}.experts.{expert}.{gate_name}")
        up = linear(h, w_up, f"{p}.experts.{expert}.{up_name}")
        hidden = linear(F.silu(gate) * up, w_down, f"{p}.experts.{expert}.down_proj")
        out.index_add_(0, position, hidden * weights[position, slot, None])
    gate = linear(x, w[f"{p}.shared_expert.gate_proj.weight"], f"{p}.shared_expert.gate_proj")
    up = linear(x, w[f"{p}.shared_expert.up_proj.weight"], f"{p}.shared_expert.up_proj")
    shared = linear(F.silu(gate) * up, w[f"{p}.shared_expert.down_proj.weight"], f"{p}.shared_expert.down_proj")
    return out + torch.sigmoid(F.linear(x, w[f"{p}.shared_expert_gate.weight"])) * shared


def check_forward(dtype, tolerance, *option):
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        base = make_base(tmp / "base", dtype)
        lora = make_adapter(tmp / "adapter", dtype)
        run_cli("--base", tmp / "base", "--adapter", tmp / "adapter", "--output", tmp / "out", *option)
        merged = load_folder(tmp / "out")
    as64 = lambda tensors: {k: v.double() for k, v in tensors.items()}  # noqa: E731
    base, lora, merged = as64(base), as64(lora), as64(merged)
    x = torch.randn(400, HIDDEN, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    for layer in range(LAYERS):
        with_merged = moe_forward_stacked(x, merged, layer)
        reference = moe_forward_lora(x, base, lora, layer)
        swapped = moe_forward_lora(x, base, lora, layer, swap=True)
        plain = moe_forward_stacked(x, base, layer)
        scale = float(reference.norm())
        error = float((with_merged - reference).norm()) / scale
        effect = float((reference - plain).norm()) / scale
        wrong = float((with_merged - swapped).norm()) / scale
        assert error < tolerance, f"layer {layer}: merged forward differs from base plus LoRA by {error}"
        assert effect > 50 * tolerance and effect > 0.1, f"layer {layer}: the adapter has too small an effect ({effect})"
        assert wrong > 50 * error and wrong > 0.05, f"layer {layer}: a gate/up swap would not be seen ({wrong} vs {error})"
        print(f"  {dtype}{' ' + ' '.join(option) if option else ''}, layer {layer}: merged vs base+LoRA {error:.2e}; "
              f"adapter effect {effect:.3f}; "
              f"against a gate/up swap {wrong:.3f}")  # fmt: skip


def test_forward_f32():
    check_forward(torch.float32, 1e-5)


def test_forward_bf16():
    # Each merged weight is rounded to 8 significant bits. Rounded to nearest, its relative error
    # is at most 2**-9; three linears in a row (gate and up, their product, down) give at most
    # about 3 * 2**-9. The default rule for this base (stochastic) picks one of the two neighbours:
    # at most 2**-8 per weight.
    check_forward(torch.bfloat16, 3 * 2.0**-9, "--rounding", "nearest")
    check_forward(torch.bfloat16, 3 * 2.0**-8)


# ---------------------------------------------------------------------------------------------
# 4: dry run, prefix, jobs, split run
# ---------------------------------------------------------------------------------------------


def test_dry_run_prefix_jobs_resume():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        base_dir, adapter_dir, out_dir = check_merge(torch.bfloat16, tmp, "ref", rounding="default")
        hashes = {p.name: sha(p) for p in sorted(out_dir.glob("*.safetensors"))}
        # the default rule (stochastic, seed 0): a second run and the options spelled out give the same bytes
        run_cli("--base", base_dir, "--adapter", adapter_dir, "--output", tmp / "out-again")
        run_cli("--base", base_dir, "--adapter", adapter_dir, "--output", tmp / "out-spelled",
                "--rounding", "stochastic", "--seed", 0)  # fmt: skip
        nearest = run_cli("--base", base_dir, "--adapter", adapter_dir, "--output", tmp / "dry-nearest",
                          "--rounding", "nearest", "--dry-run")  # fmt: skip
        assert "WARNING: --rounding nearest on a base stored in a 16-bit float type (BF16)" in nearest.stderr
        assert not (tmp / "dry-nearest").exists()

        dry = run_cli("--base", base_dir, "--adapter", adapter_dir, "--output", tmp / "dry", "--dry-run")
        modules = len(adapter_shapes())
        assert f"adapter modules matched: {modules} of {modules}; not matched: 0" in dry.stdout
        assert "DRY RUN: nothing was written." in dry.stdout
        assert "rounding rule: stochastic, seed 0 (default: target tensors are stored as BF16)" in dry.stdout
        assert "WARNING" not in dry.stderr
        assert f"{P}.1.mlp.experts.gate_up_proj" in dry.stdout and "gate 4 (0-3); up 3 (0-1, 3)" in dry.stdout
        assert "copy   model-00003-of-00003.safetensors" in dry.stdout
        assert not (tmp / "dry").exists() and not (tmp / "dry.merge_state").exists()
        assert not (tmp / "dry.merge_report.json").exists()

        make_adapter(tmp / "prefixed", torch.bfloat16, prefix="base_model.model.")
        run_cli("--base", base_dir, "--adapter", tmp / "prefixed", "--output", tmp / "out-prefixed")
        run_cli("--base", base_dir, "--adapter", adapter_dir, "--output", tmp / "out-jobs", "--jobs", 2)
        first = "model-00001-of-00003.safetensors"
        split = run_cli("--base", base_dir, "--adapter", adapter_dir, "--output", tmp / "out-split", "--only-shards", first)
        assert "Run again with --resume" in split.stdout
        assert file_list(tmp / "out-split") == [first]
        assert not (tmp / "out-split.merge_report.json").exists()
        resumed = run_cli("--base", base_dir, "--adapter", adapter_dir, "--output", tmp / "out-split", "--resume")
        assert f"done before: {first}" in resumed.stdout
        for name in ("out-again", "out-spelled", "out-prefixed", "out-jobs", "out-split"):
            assert {p.name: sha(p) for p in sorted((tmp / name).glob("*.safetensors"))} == hashes, name
            assert file_list(tmp / name) == file_list(base_dir), name
            report = json.loads((tmp / f"{name}.merge_report.json").read_text())
            assert report["adapter_modules_used"] == modules and report["adapter_modules_not_used"] == 0
        # a record of another adapter is not accepted on resume
        make_adapter(tmp / "other", torch.bfloat16, seed=5)
        refused = run_cli("--base", base_dir, "--adapter", tmp / "other", "--output", tmp / "out-split", "--resume", expect=2)
        assert "belongs to another base, adapter or rounding rule" in refused.stderr
        print("  dry run; a second run, the options spelled out, the prefix, --jobs 2, --only-shards with --resume: "
              "same bytes as the plain run")  # fmt: skip


# ---------------------------------------------------------------------------------------------
# 5: refusals
# ---------------------------------------------------------------------------------------------


def write_raw_safetensors(path: Path, tensors: dict):
    """A safetensors file with any dtype label: name -> (dtype label, shape, bytes)."""
    header, data = {}, b""
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + data)


def test_refusals():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        base_dir = tmp / "base"
        make_base(base_dir, torch.bfloat16)
        count = [0]

        def refused(needle, base=base_dir, config_extra=None, edit=None, extra_args=()):
            count[0] += 1
            adapter_dir, out_dir = tmp / f"adapter-{count[0]}", tmp / f"out-{count[0]}"
            make_adapter(adapter_dir, torch.bfloat16, config_extra=config_extra, edit=edit)
            for dry in ((), ("--dry-run",)):
                done = run_cli("--base", base, "--adapter", adapter_dir, "--output", out_dir, *extra_args, *dry, expect=2)
                assert "REFUSED" in done.stderr and "Nothing was written" in done.stderr, done.stderr
                assert needle in done.stderr, f"`{needle}` not in:\n{done.stderr}"
                assert not out_dir.exists(), "a refused run left an output folder"
                assert not Path(str(out_dir) + ".merge_state").exists()
                assert not Path(str(out_dir) + ".merge_report.json").exists()

        def rename(old, new):
            def edit(tensors):
                for kind in ("A", "B"):
                    tensors[f"{new}.lora_{kind}.weight"] = tensors.pop(f"{old}.lora_{kind}.weight")
            return edit

        def replace(key, tensor):
            def edit(tensors):
                tensors[key] = tensor.to(torch.bfloat16)
            return edit

        expert = f"{P}.0.mlp.experts.1"
        # an adapter module that matches no base tensor
        refused("matches no base tensor", edit=rename(f"{P}.0.self_attn.q_proj", f"{P}.0.self_attn.z_proj"))
        refused("matches no base tensor", edit=rename(f"{expert}.gate_proj", f"{P}.0.other.experts.1.gate_proj"))
        refused("matches no base tensor", edit=rename("lm_head", "model.lm_head"))
        # shapes that do not fit
        refused("has shape", edit=replace(f"{P}.0.self_attn.k_proj.lora_B.weight", torch.zeros(9, RANK)))
        refused("has shape", edit=replace(f"{expert}.up_proj.lora_B.weight", torch.zeros(MID + 1, RANK)))
        refused("has shape", edit=replace(f"{expert}.down_proj.lora_A.weight", torch.zeros(RANK, MID + 2)))
        refused("out of range", edit=rename(f"{expert}.down_proj", f"{P}.0.mlp.experts.{EXPERTS}.down_proj"))
        refused("rank of lora_A", edit=replace("lm_head.lora_A.weight", torch.zeros(RANK + 1, HIDDEN)))
        refused("must be 2-D", edit=replace(f"{expert}.gate_proj.lora_A.weight", torch.zeros(1, RANK, HIDDEN)))
        # adapter keys the script does not handle
        refused("is not a `lora_A.weight` or `lora_B.weight` tensor",
                edit=replace("lm_head.lora_magnitude_vector", torch.zeros(VOCAB)))  # fmt: skip
        refused("is not a `lora_A.weight` or `lora_B.weight` tensor", edit=replace("lm_head.bias", torch.zeros(VOCAB)))
        refused("has no lora_B matrix", edit=lambda tensors: tensors.pop("lm_head.lora_B.weight"))
        refused("appears twice",
                edit=replace("base_model.model.lm_head.lora_A.weight", torch.zeros(RANK, HIDDEN)))  # fmt: skip
        # settings of adapter_config.json the script does not handle
        refused("`rank_pattern` is set", config_extra={"rank_pattern": {"lm_head": 8}})
        refused("`alpha_pattern` is set", config_extra={"alpha_pattern": {"lm_head": 8}})
        refused("`use_dora` is true", config_extra={"use_dora": True})
        refused("`use_rslora` is true", config_extra={"use_rslora": True})
        refused("`fan_in_fan_out` is true", config_extra={"fan_in_fan_out": True})
        refused("`modules_to_save` is set", config_extra={"modules_to_save": ["lm_head"]})
        refused("`bias` is 'all'", config_extra={"bias": "all"})
        refused("`lora_bias` is true", config_extra={"lora_bias": True})
        refused("peft_type is 'LOHA'", config_extra={"peft_type": "LOHA"})
        refused("`r` must be a positive integer", config_extra={"r": 0})
        # quantized or packed base tensors
        def variant(name, change):
            folder = tmp / name
            make_base(folder, torch.bfloat16)
            path = folder / "model-00001-of-00003.safetensors"
            with safe_open(str(path), framework="pt") as f:
                tensors = {key: f.get_tensor(key) for key in f.keys()}
            raw = {}
            for key, tensor in tensors.items():
                label = {torch.bfloat16: "BF16", torch.float32: "F32"}[tensor.dtype]
                size = {"BF16": torch.int16, "F32": torch.int32}[label]
                raw[key] = (label, tensor.shape, tensor.view(size).numpy().tobytes())
            change(raw)
            write_raw_safetensors(path, raw)
            return folder

        q = f"{P}.0.self_attn.q_proj"
        stacked = f"{P}.0.mlp.experts.gate_up_proj"

        def int8(raw):
            raw[f"{q}.weight"] = ("I8", (2 * HIDDEN, HIDDEN), bytes(2 * HIDDEN * HIDDEN))

        def fp8(raw):
            raw[f"{q}.weight"] = ("F8_E4M3", (2 * HIDDEN, HIDDEN), bytes(2 * HIDDEN * HIDDEN))
            raw[f"{q}.weight_scale_inv"] = ("F32", (1,), bytes(4))

        def scale_only(raw):
            raw[f"{q}.weight_scale"] = ("F32", (1,), bytes(4))

        def packed(raw):
            del raw[f"{q}.weight"]
            raw[f"{q}.weight_packed"] = ("I32", (2 * HIDDEN, 3), bytes(2 * HIDDEN * 3 * 4))
            raw[f"{q}.weight_shape"] = ("I64", (2,), bytes(16))

        def stacked_int(raw):
            raw[stacked] = ("U8", (EXPERTS, 2 * MID, HIDDEN), bytes(EXPERTS * 2 * MID * HIDDEN))

        refused("has dtype I8", base=variant("base-int8", int8))
        refused("a merge into it is not exact", base=variant("base-fp8", fp8))
        refused("quantized or packed weight", base=variant("base-scale", scale_only))
        refused("quantized or packed weight", base=variant("base-packed", packed))
        refused("has dtype U8", base=variant("base-stacked-int", stacked_int))
        # a base tensor of the right name with another number of dimensions
        def conv(raw):
            raw[f"{q}.weight"] = ("BF16", (2 * HIDDEN, HIDDEN, 1), bytes(2 * HIDDEN * HIDDEN * 2))

        refused("has shape", base=variant("base-conv", conv))

        # the output folder
        adapter_dir = tmp / "adapter-ok"
        make_adapter(adapter_dir, torch.bfloat16)
        (tmp / "busy").mkdir()
        (tmp / "busy" / "file.txt").write_text("already here")
        done = run_cli("--base", base_dir, "--adapter", adapter_dir, "--output", tmp / "busy", expect=2)
        assert "exists and is not empty" in done.stderr and file_list(tmp / "busy") == ["file.txt"]
        done = run_cli("--base", base_dir, "--adapter", adapter_dir, "--output", base_dir / "merged", expect=2)
        assert "lies inside it" in done.stderr and not (base_dir / "merged").exists()
        done = run_cli("--base", base_dir, "--adapter", adapter_dir, "--output", tmp / "x", "--only-shards", "nope", expect=2)
        assert "not a safetensors file of the base" in done.stderr and not (tmp / "x").exists()
        print(f"  {count[0]} refusals, each as a full run and as a dry run: exit status 2, nothing written")


def test_two_modules_on_one_region_is_refused():
    """Two adapter names that land on the same expert slice."""
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        make_base(tmp / "base", torch.bfloat16)
        make_adapter(tmp / "adapter", torch.bfloat16)
        plan = merge.build_plan(tmp / "base", tmp / "adapter")
        assert plan["adapter_modules_not_used"] == 0
        # `experts.01.` and `experts.1.` both name expert 1
        make_adapter(
            tmp / "double",
            torch.bfloat16,
            edit=lambda t: t.update({
                f"{P}.0.mlp.experts.01.down_proj.lora_A.weight": t[f"{P}.0.mlp.experts.1.down_proj.lora_A.weight"].clone(),
                f"{P}.0.mlp.experts.01.down_proj.lora_B.weight": t[f"{P}.0.mlp.experts.1.down_proj.lora_B.weight"].clone(),
            }),
        )
        try:
            merge.build_plan(tmp / "base", tmp / "double")
        except merge.Refused as refusal:
            assert any("land on the same region" in p for p in refusal.problems), refusal.problems
        else:
            raise AssertionError("two modules on one region were accepted")
        done = run_cli("--base", tmp / "base", "--adapter", tmp / "double", "--output", tmp / "out", expect=2)
        assert "land on the same region" in done.stderr and not (tmp / "out").exists()
        print("  two adapter names for one expert slice: refused")


# ---------------------------------------------------------------------------------------------
# 6: rounding
# ---------------------------------------------------------------------------------------------


def test_bf16_rounding_is_nearest_even():
    g = torch.Generator().manual_seed(3)
    values = torch.cat(
        [
            torch.randn(200_000, generator=g) * 0.05,
            torch.randn(50_000, generator=g) * 1e-30,
            torch.randn(50_000, generator=g) * 1e30,
            torch.tensor([0.0, -0.0, 1.0, 1.0 + 2**-8, 1.0 + 3 * 2**-8, 1.0 + 2**-7, -1.0 - 2**-8, 2.0 - 2**-9]),
        ]
    ).float()
    bits = values.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16  # nearest, ties to even, in integers
    expected = (rounded & 0xFFFF).to(torch.int32)
    got = values.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    assert torch.equal(got, expected)
    # the two ties: 1 + 2**-8 goes down to 1.0 (even), 1 + 3 * 2**-8 goes up to 1 + 2**-6
    assert float(torch.tensor(1.0 + 2**-8).to(torch.bfloat16)) == 1.0
    assert float(torch.tensor(1.0 + 3 * 2**-8).to(torch.bfloat16)) == 1.0 + 2**-6
    print(f"  {values.numel():,} float32 values: torch's bfloat16 conversion is round to nearest, ties to even")


# ---------------------------------------------------------------------------------------------
# 7: the stochastic rounding rule
# ---------------------------------------------------------------------------------------------


def test_stochastic_round_function():
    g = torch.Generator().manual_seed(11)
    for dtype, int_dtype, bits in ((torch.bfloat16, torch.int16, 8), (torch.float16, torch.int16, 11)):
        base = (torch.randn(400_000, generator=g) * 0.02).to(dtype).float()  # values on the grid
        x = base + torch.randn(400_000, generator=g) * 2e-5  # plus a delta below the step
        special = torch.tensor([0.0, -0.0, 1.0, -1.0, 0.5, 1e-45, -1e-45, 1.0 + 2**-12, -1.0 - 2**-12, 2.0 - 2**-12])
        x = torch.cat([x, special])
        out = merge.stochastic_round(torch, x, dtype, int_dtype, torch.Generator().manual_seed(1))
        assert out.dtype == dtype and bool(torch.isfinite(out.float()).all())
        near = x.to(dtype).float()
        o = out.float()
        # each value is the nearest value or the neighbour on the other side of x
        other_side = (o - x) * (near - x) <= 0
        assert bool(((o == near) | other_side).all())
        _, exponent = torch.frexp(x.double())
        step = torch.ldexp(torch.ones_like(x, dtype=torch.float64), torch.clamp(exponent - bits, min=-133 if bits == 8 else -24))
        assert bool(((o.double() - x.double()).abs() <= step * (1 + 1e-9)).all()), "further than one step"
        # values that are on the grid stay
        on_grid = near == x
        assert bool((o[on_grid] == x[on_grid]).all()) and int(on_grid.sum()) >= 5
        # unbiased: the summed error is within 5 standard deviations of zero. An element at the
        # fraction f of a step from its nearest value has the variance f * (1 - f) * step**2.
        error = (o.double() - x.double())[: 400_000]
        frac = ((x.double() - near.double()).abs() / step)[: 400_000].clamp(0, 1)
        spread = float((frac * (1 - frac) * step[: 400_000] ** 2).sum().sqrt())
        assert abs(float(error.sum())) < 5 * spread, (float(error.sum()), spread)
        # and it is not the nearest rule: a real share of the values takes the further neighbour
        share = float((o != near).float().mean())
        assert 0.05 < share < 0.5, share
        again = merge.stochastic_round(torch, x, dtype, int_dtype, torch.Generator().manual_seed(1))
        assert torch.equal(again.view(int_dtype), out.view(int_dtype))
        print(f"  {dtype}: one of two neighbours, summed error {float(error.sum()):+.2e} (spread {spread:.2e}), "
              f"{share:.0%} of the values take the further neighbour")  # fmt: skip
    # a stored dtype as wide as the arithmetic: nothing to round
    x = torch.randn(1000, generator=g)
    assert torch.equal(merge.stochastic_round(torch, x, torch.float32, torch.int32, torch.Generator().manual_seed(1)), x)


def make_small_delta_case(tmp: Path):
    """A base in bfloat16 and an adapter whose delta is about a quarter of the rounding step."""
    g = torch.Generator().manual_seed(21)
    hidden, mid, experts, vocab, rank = 512, 128, 2, 300, 4
    rand = lambda *shape: (torch.randn(*shape, generator=g) * 0.02).to(torch.bfloat16)  # noqa: E731
    base = {
        "lm_head.weight": rand(vocab, hidden),
        f"{P}.0.mlp.experts.gate_up_proj": rand(experts, 2 * mid, hidden),
        f"{P}.0.mlp.experts.down_proj": rand(experts, hidden, mid),
    }
    (tmp / "base").mkdir()
    save_file(base, str(tmp / "base" / "model.safetensors"))
    shapes = {"lm_head": (vocab, hidden)}
    for expert in range(experts):
        shapes[f"{P}.0.mlp.experts.{expert}.gate_proj"] = (mid, hidden)
        shapes[f"{P}.0.mlp.experts.{expert}.up_proj"] = (mid, hidden)
        shapes[f"{P}.0.mlp.experts.{expert}.down_proj"] = (hidden, mid)
    lora = {}
    for module, (out, inp) in shapes.items():
        lora[f"{module}.lora_A.weight"] = (torch.randn(rank, inp, generator=g) * 0.05).to(torch.bfloat16)
        lora[f"{module}.lora_B.weight"] = (torch.randn(out, rank, generator=g) * 1.5e-4).to(torch.bfloat16)
    (tmp / "adapter").mkdir()
    save_file(lora, str(tmp / "adapter" / "adapter_model.safetensors"))
    (tmp / "adapter" / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": rank, "lora_alpha": 8}))
    return base, lora, 2.0


def test_small_delta_nearest_and_stochastic():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        base, lora, scale = make_small_delta_case(tmp)
        common = ("--base", tmp / "base", "--adapter", tmp / "adapter")
        near_run = run_cli(*common, "--output", tmp / "nearest", "--rounding", "nearest")
        assert "WARNING: --rounding nearest on a base stored in a 16-bit float type (BF16)" in near_run.stderr
        run_cli(*common, "--output", tmp / "default")  # the default for this base: stochastic, seed 0
        run_cli(*common, "--output", tmp / "stochastic", "--rounding", "stochastic")
        run_cli(*common, "--output", tmp / "again", "--rounding", "stochastic", "--jobs", 2)
        run_cli(*common, "--output", tmp / "seed1", "--rounding", "stochastic", "--seed", 1)
        assert "NOTE: many delta elements are smaller than half the rounding step" in near_run.stdout
        name = "model.safetensors"
        assert sha(tmp / "stochastic" / name) == sha(tmp / "again" / name), "same seed, different bytes"
        assert sha(tmp / "stochastic" / name) == sha(tmp / "default" / name), "the default is not stochastic, seed 0"
        default_report = json.loads((tmp / "default.merge_report.json").read_text())
        assert default_report["rounding"] == "stochastic" and default_report["seed"] == 0
        assert sha(tmp / "stochastic" / name) != sha(tmp / "seed1" / name), "another seed, same bytes"
        assert sha(tmp / "stochastic" / name) != sha(tmp / "nearest" / name)
        refused = run_cli(*common, "--output", tmp / "nearest", "--rounding", "stochastic", "--resume", expect=2)
        assert "rounding rule" in refused.stderr

        reports = {k: json.loads((tmp / f"{k}.merge_report.json").read_text()) for k in ("nearest", "stochastic")}
        assert reports["nearest"]["rounding"] == "nearest" and reports["stochastic"]["rounding"] == "stochastic"
        merged = {k: load_folder(tmp / k) for k in ("nearest", "stochastic")}
        g = torch.Generator().manual_seed(5)
        for tensor, value in base.items():
            w = value.double()
            exact = w.clone()
            if tensor == "lm_head.weight":
                parts = [("lm_head", exact)]
            else:
                parent = tensor.rsplit(".", 1)[0]
                mid = 128
                parts = []
                for expert in range(2):
                    if tensor.endswith("down_proj"):
                        parts.append((f"{parent}.{expert}.down_proj", exact[expert]))
                    else:
                        parts.append((f"{parent}.{expert}.gate_proj", exact[expert, :mid]))
                        parts.append((f"{parent}.{expert}.up_proj", exact[expert, mid:]))
            for module, view in parts:
                view += scale * (lora[f"{module}.lora_B.weight"].double() @ lora[f"{module}.lora_A.weight"].double())
            delta = exact - w
            carried = {}
            for rule in ("nearest", "stochastic"):
                stored = merged[rule][tensor].double() - w
                carried[rule] = float((stored * delta).sum() / delta.square().sum())
                step = spacing(exact, torch.bfloat16)
                error = (merged[rule][tensor].double() - exact).abs()
                slack = 8 * 2.0**-24 * (w.abs() + delta.abs())
                limit = (0.5 if rule == "nearest" else 1.0) * step + slack
                assert bool((error <= limit).all()), f"{tensor}, {rule}: further than the rule allows"
                entry = next(t for t in reports[rule]["changed_tensors"] if t["name"] == tensor)
                assert abs(entry["delta_carried"] - carried[rule]) < 1e-3, (tensor, rule)
            assert carried["nearest"] < 0.85, f"{tensor}: nearest carries {carried['nearest']}"
            assert 0.95 < carried["stochastic"] < 1.05, f"{tensor}: stochastic carries {carried['stochastic']}"
        assert reports["nearest"]["delta_carried"] < 0.85 and 0.97 < reports["stochastic"]["delta_carried"] < 1.03

        # what it means for the output: inputs inside the adapter's input subspace (rows of A)
        w = base["lm_head.weight"].double()
        a = lora["lm_head.lora_A.weight"].double()
        b = lora["lm_head.lora_B.weight"].double()
        x = torch.randn(64, a.shape[0], generator=g, dtype=torch.float64) @ a  # 64 inputs in the span of A
        wanted = F.linear(x, w) + scale * F.linear(F.linear(x, a), b)
        effect = float((wanted - F.linear(x, w)).norm())
        error = {rule: float((F.linear(x, merged[rule]["lm_head.weight"].double()) - wanted).norm()) / effect
                 for rule in ("nearest", "stochastic")}  # fmt: skip
        assert error["stochastic"] < 0.6 * error["nearest"], error
        print(f"  delta of a quarter step: nearest carries {reports['nearest']['delta_carried']:.2f} of the delta, "
              f"stochastic {reports['stochastic']['delta_carried']:.2f}; error of the adapter's effect on inputs in "
              f"its subspace: nearest {error['nearest']:.2f}, stochastic {error['stochastic']:.2f}")  # fmt: skip


TESTS = [
    test_bf16_rounding_is_nearest_even,
    test_merge_bf16,
    test_merge_f32,
    test_merge_f16,
    test_small_blocks_same_bytes,
    test_forward_f32,
    test_forward_bf16,
    test_dry_run_prefix_jobs_resume,
    test_refusals,
    test_two_modules_on_one_region_is_refused,
    test_stochastic_round_function,
    test_small_delta_nearest_and_stochastic,
]

if __name__ == "__main__":
    print(f"python {sys.version.split()[0]}, torch {torch.__version__}")
    for test in TESTS:
        print(test.__name__)
        test()
    print(f"ALL {len(TESTS)} TESTS PASSED")
