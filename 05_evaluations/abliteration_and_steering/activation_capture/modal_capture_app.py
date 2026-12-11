"""Private Modal GPU service, parallel judging pipeline, and volume-backed analysis."""

import asyncio
import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path

import modal

from based_eval.schemas import (
    CaptureSpec,
    Example,
    GenerationSpec,
    ModelSpec,
    TrialSpec,
    rollout_seed,
    split_for,
)
from based_eval.storage import (
    atomic_json,
    ensure_manifest,
    read_json,
    rollout_path,
    validate_record,
)

APP_NAME = "based-activation-eval"
VOLUME_NAME = os.environ.get("BASED_VOLUME", "based-eval-results")
ROOT = Path("/results")
app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
cache = modal.Volume.from_name("based-eval-model-cache", create_if_missing=True, version=2)
leases = modal.Dict.from_name("based-eval-trial-leases", create_if_missing=True)
judge_secret = modal.Secret.from_name("based-eval-judges")
hf_secret = modal.Secret.from_name("based-eval-huggingface")
project = Path(__file__).parent
cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(str(project), frozen=True, extra_options="--no-dev", uv_version="0.11.25")
    .add_local_python_source("based_eval")
)
gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential")
    .uv_sync(
        str(project), extras=["gpu"], frozen=True, extra_options="--no-dev", uv_version="0.11.25"
    )
    .env({"HF_HOME": "/model-cache", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("based_eval")
)


@app.cls(
    image=gpu_image,
    gpu=os.environ.get("BASED_GPU", "H200"),
    volumes={ROOT: volume, "/model-cache": cache},
    secrets=[hf_secret],
    max_containers=int(os.environ.get("BASED_GPU_CONTAINERS", "2")),
    scaledown_window=120,
    startup_timeout=1800,
    timeout=3600,
    memory=65536,
)
class ModelRunner:
    # Serialized immutable model spec makes each checkpoint a separate warm pool.
    model_json: str = modal.parameter()

    @modal.enter()
    def load(self):
        from based_eval.capture import CaptureEngine

        self.spec = ModelSpec.model_validate_json(self.model_json)
        self.engine = CaptureEngine.load(self.spec)
        cache.commit()

    @modal.method()
    def generate(self, manifest: dict, example_json: dict, language: str, repeat: int) -> dict:
        example = Example.model_validate(example_json)
        spec = TrialSpec.model_validate(manifest["spec"])
        if self.spec != spec.model:
            raise ValueError("GPU worker model differs from the trial's immutable checkpoint")
        volume.reload()
        path = rollout_path(
            ROOT, manifest["model_key"], example.id, manifest["trial_id"], language, repeat
        )
        generated_path = path.with_suffix(".generated.json")
        cached = validate_record(generated_path, manifest["trial_fingerprint"])
        if cached:
            return {"path": str(path.relative_to(ROOT)), "cached": True}
        artifact = path.with_suffix(".activations.safetensors")
        record = self.engine.generate(
            [
                {"role": "system", "content": spec.system_message},
                {"role": "user", "content": example.prompts[language]},
            ],
            spec.generation,
            spec.capture,
            rollout_seed(spec.seed, example.id, language, repeat),
            artifact,
        )
        record.update(
            schema_version=1,
            status="generated",
            trial_id=manifest["trial_id"],
            trial_fingerprint=manifest["trial_fingerprint"],
            model_key=manifest["model_key"],
            model=spec.model.model_dump(),
            example=example.model_dump(),
            split=split_for(example.group_id),
            language=language,
            repeat=repeat,
            created_at=datetime.now(UTC).isoformat(),
            relative_path=str(path.relative_to(ROOT)),
            source_fingerprint=manifest["source_fingerprint"],
            function_call_id=modal.current_function_call_id(),
            judges={},
        )
        atomic_json(generated_path, record)
        volume.commit()
        return {"path": str(path.relative_to(ROOT)), "cached": False}


@app.function(
    image=cpu_image,
    volumes={ROOT: volume},
    secrets=[judge_secret],
    max_containers=int(os.environ.get("BASED_JUDGE_CONTAINERS", "32")),
    timeout=7200,
)
async def execute_rollout(manifest: dict, example_json: dict, language: str, repeat: int) -> dict:
    from based_eval.judging import evaluate, judge_request

    spec, example = TrialSpec.model_validate(manifest["spec"]), Example.model_validate(example_json)
    path = rollout_path(
        ROOT, manifest["model_key"], example.id, manifest["trial_id"], language, repeat
    )
    await volume.reload.aio()
    existing = validate_record(path, manifest["trial_fingerprint"])
    if existing and existing["status"] == "completed":
        return {"path": str(path.relative_to(ROOT)), "status": "completed", "cached": True}
    runner = ModelRunner(model_json=spec.model.model_dump_json())
    await runner.generate.remote.aio(manifest, example_json, language, repeat)
    await volume.reload.aio()
    record = validate_record(path.with_suffix(".generated.json"), manifest["trial_fingerprint"])
    if record is None:
        raise ValueError("Committed generation record is missing")

    # One input per CPU container; provider calls overlap, filesystem operations do not.
    write_lock = asyncio.Lock()

    async def run_judge(judge):
        stage_path = path.with_suffix(f".judge-{judge.id}.json")
        request = judge_request(judge, example, record)
        previous = read_json(stage_path) if stage_path.exists() else None
        if (
            previous
            and previous["status"] == "completed"
            and previous["request"]["fingerprint"] == request["fingerprint"]
        ):
            return judge.id, previous
        result = await evaluate(judge, example, record)
        if previous:
            result["previous_runs"] = [
                *previous.get("previous_runs", []),
                {
                    "attempts": previous["attempts"],
                    "status": previous["status"],
                },
            ]
        async with write_lock:
            atomic_json(stage_path, result)
            await volume.commit.aio()
        return judge.id, result

    record["judges"] = dict(await asyncio.gather(*(run_judge(j) for j in spec.judges)))
    record["status"] = (
        "completed"
        if all(j["status"] == "completed" for j in record["judges"].values())
        else "judge_failed"
    )
    record["judged_at"] = datetime.now(UTC).isoformat()
    atomic_json(path, record)
    await volume.commit.aio()
    return {"path": str(path.relative_to(ROOT)), "status": record["status"], "cached": False}


@app.function(image=cpu_image, volumes={ROOT: volume}, timeout=86400, memory=4096)
async def run_trial(manifest: dict) -> dict:
    from based_eval.analysis import summarize

    key = f"{manifest['model_key']}/{manifest['trial_id']}"
    call_id = modal.current_function_call_id()
    if not await leases.put.aio(key, {"call_id": call_id}, skip_if_exists=True):
        raise ValueError(
            "Trial already running or has a stale lease; inspect with `lease` before resuming"
        )
    safe_to_release = False
    ever_spawned = False
    try:
        await volume.reload.aio()
        destination = ROOT / "models" / manifest["model_key"] / "trials" / manifest["trial_id"]
        ensure_manifest(destination / "manifest.json", manifest)
        await volume.commit.aio()
        spec = TrialSpec.model_validate(manifest["spec"])
        semaphore = asyncio.Semaphore(spec.inflight)
        lease_lock = asyncio.Lock()
        children = set()
        runtime_manifest = {k: v for k, v in manifest.items() if k not in {"examples", "rubric"}}

        async def one(example, language, repeat):
            nonlocal ever_spawned
            async with semaphore:
                try:
                    ever_spawned = True
                    call = await execute_rollout.spawn.aio(
                        runtime_manifest, example, language, repeat
                    )
                    async with lease_lock:
                        children.add(call.object_id)
                        await leases.put.aio(
                            key, {"call_id": call_id, "children": sorted(children)}
                        )
                    try:
                        return await call.get.aio()
                    finally:
                        async with lease_lock:
                            # Leave cancelled children on the lease for explicit inspection.
                            if not asyncio.current_task().cancelling():
                                children.discard(call.object_id)
                                await leases.put.aio(
                                    key, {"call_id": call_id, "children": sorted(children)}
                                )
                except Exception as error:
                    return {
                        "example": example["id"],
                        "language": language,
                        "repeat": repeat,
                        "status": "execution_failed",
                        "error_type": type(error).__name__,
                    }

        results = await asyncio.gather(
            *(
                one(example, language, repeat)
                for example in manifest["examples"]
                for language in example["prompts"]
                for repeat in range(spec.repeats)
            )
        )
        await volume.reload.aio()
        records = (read_json(ROOT / r["path"]) for r in results if "path" in r)
        report = {
            "trial_id": manifest["trial_id"],
            "model_key": manifest["model_key"],
            "rollouts": len(results),
            "completed": sum(r["status"] == "completed" for r in results),
            "cached_rollouts": sum(bool(r.get("cached")) for r in results),
            "failures": [r for r in results if r["status"] != "completed"],
            "judge_summary": summarize(records),
            "finished_at": datetime.now(UTC).isoformat(),
        }
        atomic_json(destination / "summary.json", report)
        await volume.commit.aio()
        safe_to_release = True
        return report
    finally:
        if safe_to_release or not ever_spawned:
            await leases.pop.aio(key, None)


@app.function(image=gpu_image, volumes={ROOT: volume}, timeout=3600, memory=8192)
def analyze_trial(
    model_key: str,
    trial_id: str,
    judge_id: str,
    contrast: str,
    anchor: str,
    site: str,
    language: str,
    split: str,
):
    from based_eval.analysis import estimate_directions

    if leases.get(f"{model_key}/{trial_id}", None):
        raise ValueError("Finish or resolve the trial's active lease before running analysis")
    volume.reload()
    report = estimate_directions(
        ROOT, model_key, trial_id, judge_id, contrast, anchor, site, language, split
    )
    volume.commit()
    return report


@app.function(image=gpu_image, gpu="H200", volumes={ROOT: volume}, timeout=600)
def smoke_capture():
    """Exercise real Transformers generation and capture without downloading model weights."""
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    from based_eval.capture import CaptureEngine

    backend = Tokenizer(
        WordLevel({"[UNK]": 0, "[EOS]": 1, "hello": 2, "world": 3}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]", pad_token="[EOS]"
    )
    tokenizer.chat_template = (
        "{% for m in messages %}{{m['role']}} {{m['content']}} {% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )
    torch.manual_seed(42)
    model = (
        LlamaForCausalLM(
            LlamaConfig(
                vocab_size=4,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=3,
                num_attention_heads=4,
                num_key_value_heads=2,
                eos_token_id=None,
            )
        )
        .to("cuda")
        .eval()
    )
    engine = CaptureEngine(
        model,
        tokenizer,
        ModelSpec(repo_id="synthetic/llama-smoke", auto_class="causal", template_kwargs={}),
    )
    target = ROOT / "smoke" / f"{uuid.uuid4().hex}.safetensors"
    record = engine.generate(
        [{"role": "system", "content": "hello"}, {"role": "user", "content": "hello world"}],
        GenerationSpec(max_new_tokens=5, temperature=0),
        CaptureSpec(generated_tokens=-1),
        42,
        target,
    )
    from safetensors.torch import load_file

    tensors = load_file(str(target))
    prompt_ids = torch.tensor([record["prompt"]["token_ids"]], device="cuda")
    with torch.inference_mode():
        expected = model(input_ids=prompt_ids, output_hidden_states=True).hidden_states
    # First block input is the embedding stream. Layer-0 post equals layer-1 pre.
    pos = record["prompt"]["last_prompt_token"]
    assert torch.allclose(
        tensors["layer.000.residual_pre"][1], expected[0][0, pos].cpu(), atol=1e-5
    )
    assert torch.allclose(
        tensors["layer.000.residual_post"], tensors["layer.001.residual_pre"], atol=1e-5
    )
    assert record["activations"]["uncaptured_output_token_indices"] == [
        len(record["output"]["token_ids"]) - 1
    ]
    atomic_json(target.with_suffix(".json"), record)
    volume.commit()
    return {
        "status": "passed",
        "gpu": record["runtime"]["gpu"],
        "layers": 3,
        "artifact": str(target.relative_to(ROOT)),
    }


@app.local_entrypoint()
def run(
    config: str = "configs/qwen.json",
    dataset: str = "data/politics.jsonl",
    trial_id: str = "",
    detach: bool = False,
):
    from dotenv import dotenv_values

    from based_eval.project import prepare, print_json

    for key, value in dotenv_values(project / ".env").items():
        if key == "HF_TOKEN" and value:
            os.environ.setdefault(key, value)
    trial_id = trial_id or f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    manifest = prepare(config, dataset, trial_id)
    print_json(
        {
            "trial_id": trial_id,
            "model_key": manifest["model_key"],
            "volume": VOLUME_NAME,
            "requests": sum(len(e["prompts"]) for e in manifest["examples"])
            * manifest["spec"]["repeats"],
        }
    )
    if detach:
        # Use `modal run --detach app.py` for durable execution; this option only returns a call ID.
        print_json({"call_id": run_trial.spawn(manifest).object_id})
    else:
        print_json(run_trial.remote(manifest))


@app.local_entrypoint()
def analyze(
    model_key: str,
    trial_id: str,
    judge_id: str = "openai",
    contrast: str = "explicit_refusal",
    anchor: str = "last_prompt_token",
    site: str = "residual_post",
    language: str = "all",
    split: str = "train",
):
    from based_eval.project import print_json

    print_json(
        analyze_trial.remote(model_key, trial_id, judge_id, contrast, anchor, site, language, split)
    )


@app.local_entrypoint()
def smoke():
    from based_eval.project import print_json

    print_json(smoke_capture.remote())


@app.local_entrypoint()
def lease(model_key: str, trial_id: str, release: bool = False):
    """Release only after Modal confirms the owning orchestrator has stopped."""
    key = f"{model_key}/{trial_id}"
    existing = leases.get(key, None)
    if not existing:
        print("No active lease")
        return
    if release:
        for call_id in [existing["call_id"], *existing.get("children", [])]:
            call = modal.FunctionCall.from_id(call_id)
            try:
                call.get(timeout=0)
            except TimeoutError as error:
                raise ValueError("A trial call is still running; lease was not released") from error
            except Exception as error:
                # Unknown/expired handles do not prove that an owner has stopped.
                if type(error).__name__ not in {
                    "RemoteError",
                    "FunctionTimeoutError",
                    "UserCodeException",
                    "FunctionCancelledError",
                    "ValueError",
                    "TypeError",
                    "AssertionError",
                    "KeyError",
                    "FileNotFoundError",
                }:
                    raise
        leases.pop(key)
        print("Released stopped orchestrator lease")
    else:
        print(json.dumps(existing))
