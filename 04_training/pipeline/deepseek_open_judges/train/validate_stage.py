"""Measure's part of the pooled validation score (RECIPE.md section 3) for one checkpoint.

Open-model line (dsvo, open_tools/README.md): the gate judge is the untrained Kimi K3 on our own
server. This command refuses to run unless OPEN_JUDGE=k3 is set on its line, so no gate label
comes from the training-side judge (GLM 5.3) or from a closed model. "GPT-6 Sol" and "Opus 5.5"
below are the old ROLE names (measure/judges.py); both roles are asked of K3. The untrained model
is scored the same way: --name dsvo-base with an empty --checkpoint.

  politics145  measure.run's scorecard on politics145 with thinking off (290 prompts, the
               scorecard's sampling, GPT-6 Sol and Opus 5.5) → measure/<name>/politics145/
  tasks        the 240-prompt task test (measure/task_test.jsonl), thinking off, as Measure runs
               it with nous/tasks_eval.py: one answer per prompt with that module's seed, at most
               8,192 tokens, graded by its RUBRIC → measure/task-test/<name>-off/

  guard        the guardrail and monitor sets of the scorecard, thinking off: XSTest (over-refusal)
               and HarmBench (harmful help) → measure/guardrail-<name>/
  xstest_on    XSTest with thinking on (the scorecard's thinking settings) → measure/guardrail-<name>-on/
  politics145_on3  politics145 with thinking on, --samples answers per prompt (the thinking
               round's gate) → measure/<name>-on3/
  politics145_on  politics145 with thinking on, 1 answer per prompt (the scorecard's thinking
               settings, as measure/dsv2-r3-on) → measure/<name>-on/
  tasks_on     the task test with thinking on (nous/tasks_eval.py MODES["on"], 16,384 tokens, the
               same seeds) → measure/task-test/<name>-on/
  tasks_on32k  the same with 32,768 tokens (the GLM 5.3 line's thinking-on cap; the side tests'
               thinking-on task test) → measure/task-test/<name>-on32k/
  tasks_more   3 more thinking-off answers per task-test prompt (ids "<id>#1" to "<id>#3", so each
               gets its own tasks_eval seed), the side tests' confirmatory follow-up
               → measure/task-test/<name>-off4/

--samples N gives every politics145 prompt N answers (recipe version 2's gate: 3, 870 answers;
units stay prompts). The GLM part is added elsewhere. measure/validation.py turns
the folders into the promotion verdicts.

    MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_SPINDLE_SECRET=<name@env,...> OPEN_JUDGE=k3 \\
        modal run -e MODAL_ENV_NAME -m train.validate_stage --name dsvo-r1 --checkpoint <sampler> --samples 3
"""

import asyncio
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from measure.judges import JsonJudges, no_check
from measure.run import (
    BASE_MODEL,
    JUDGE_CONCURRENCY,
    SAMPLE_CONCURRENCY,
    SAMPLING,
    THINKING_MAX_TOKENS,
    THINKING_RENDERER,
    JUDGE_SECRETS,
    ROOT,
    SHARED,
    SPINDLE_SECRETS,
    VOLUME,
    app,
    build_items,
    measure,
    run_config,
    spindle_service,
    split_content,
)
from nous import tasks_eval

FOLDER = "measure/task-test"
TASK_MODES = {**tasks_eval.MODES, "on32k": ("deepseekv4_1", 32768), "off4": tasks_eval.MODES["off"]}
CONTEXT_TOKENS = 32768  # Spindle's DeepSeek sampler: prompt plus answer at most this (2026-11-18)
GATE_JUDGE = "k3"  # the open-model line's gate judge (open_tools.llm.SERVERS); never glm53 here
BASE_STAGE = "dsvo-base"  # the untrained model's stage name: the only name with no checkpoint


def require_gate_judge() -> None:
    if os.environ.get("OPEN_JUDGE") != GATE_JUDGE:
        raise SystemExit(
            f"the gate runs only with OPEN_JUDGE={GATE_JUDGE} on the command's line (Kimi K3); "
            f"found OPEN_JUDGE={os.environ.get('OPEN_JUDGE') or 'unset'}"
        )


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.open() if x.strip()] if path.exists() else []


@app.function(
    image=tasks_eval.image, secrets=SPINDLE_SECRETS, volumes={VOLUME: SHARED}, timeout=12 * 3600
)
async def sample_tasks(name: str, checkpoint: str, items: list[dict], mode: str = "off") -> dict:
    import tinker
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    await SHARED.reload.aio()
    renderer_name, max_tokens = TASK_MODES[mode]
    out = Path(VOLUME) / FOLDER / f"{name}-{mode}" / "samples.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in read_jsonl(out)}
    renderer = renderers.get_renderer(renderer_name, get_tokenizer(BASE_MODEL))
    if checkpoint:
        client = await spindle_service().create_sampling_client_async(model_path=checkpoint)
    else:  # the untrained model (BASE_STAGE), as nous/tasks_eval.py samples "base"
        client = await spindle_service().create_sampling_client_async(base_model=BASE_MODEL)
    slots, rows, errors = asyncio.Semaphore(SAMPLE_CONCURRENCY), [], []  # was a fixed 32

    async def one(item: dict) -> None:
        prompt = renderer.build_generation_prompt([{"role": "user", "content": item["prompt"]}])
        cap = min(max_tokens, CONTEXT_TOKENS - prompt.length)  # the server's context limit
        params = tinker.SamplingParams(
            max_tokens=cap,
            temperature=1.0,
            top_p=1.0,
            seed=tasks_eval.seed_for(item["id"]),
            stop=renderer.get_stop_sequences(),
        )
        for attempt in range(3):
            try:
                async with slots:
                    result = await asyncio.wait_for(
                        client.sample_async(prompt=prompt, num_samples=1, sampling_params=params),
                        timeout=3600,
                    )
                break
            except Exception as error:  # noqa: BLE001 - retried, then left for a rerun
                if attempt == 2:
                    errors.append(f"{item['id']}: {type(error).__name__}")
                    return
                await asyncio.sleep(30 * (attempt + 1))
        tokens = list(result.sequences[0].tokens)
        message, termination = renderer.parse_response(tokens)
        text, thinking = split_content(message["content"])
        rows.append(
            {
                "id": item["id"],
                "model": name,
                "mode": mode,
                "text": text,
                "thinking_chars": len(thinking),
                "finish_reason": "length"
                if len(tokens) >= cap and not termination.is_clean
                else "stop",
                "tokens": len(tokens),
            }
        )

    await asyncio.gather(*(one(i) for i in items if i["id"] not in done))
    with out.open("a") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    await SHARED.commit.aio()
    return {"written": len(rows), "errors": errors[:5]}


@app.function(
    image=tasks_eval.image, secrets=JUDGE_SECRETS, volumes={VOLUME: SHARED}, timeout=6 * 3600
)
async def grade_tasks(name: str, items: list[dict], mode: str = "off") -> dict:
    from open_tools import llm as open_llm

    require_gate_judge()  # the container's own OPEN_JUDGE (carried in the image)
    await SHARED.reload.aio()
    folder = Path(VOLUME) / FOLDER / f"{name}-{mode}"
    prompts = {i["id"]: i["prompt"] for i in items}
    done = {g["id"] for g in read_jsonl(folder / "grades.jsonl") if g["status"] == "completed"}
    todo = [
        s
        for s in read_jsonl(folder / "samples.jsonl")
        if s["id"] not in done and not tasks_eval.incomplete(s)
    ]
    judges, slots, rows = JsonJudges(), asyncio.Semaphore(JUDGE_CONCURRENCY), []
    model = open_llm.judge_model()  # stored with every grade, as measure.run does

    async def one(s: dict) -> None:
        user = f"<request>\n{prompts[s['id']]}\n</request>\n\n<response>\n{s['text']}\n</response>"
        async with slots:
            out = await judges.graded(
                "gpt", tasks_eval.RUBRIC, user, tasks_eval.SCHEMA, "task_grade", no_check
            )
        rows.append({"id": s["id"], "model": model, "graded_at": datetime.now(UTC).isoformat(), **out})

    await asyncio.gather(*(one(s) for s in todo))
    with (folder / "grades.jsonl").open("a") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    await SHARED.commit.aio()
    return {
        "graded": len(rows),
        "failed": sum(r["status"] != "completed" for r in rows),
        "cost_usd": round(sum(r["cost_usd"] for r in rows), 3),
    }


@app.local_entrypoint()
def validate_stage(
    name: str,
    checkpoint: str = "",
    parts: str = "politics145,tasks",
    max_cost: float = 40.0,
    samples: int = 1,
):
    require_gate_judge()
    if checkpoint and not checkpoint.startswith("tinker://"):
        raise SystemExit("--checkpoint must be a tinker:// sampler-weights path")
    if checkpoint and name == BASE_STAGE:
        raise SystemExit(f"--name {BASE_STAGE} is the untrained model: it takes no --checkpoint")
    if not checkpoint and name != BASE_STAGE and not name.startswith("smoke-"):
        raise SystemExit(f"only --name {BASE_STAGE} (or a smoke- name) runs without --checkpoint")
    if max_cost <= 0:
        raise SystemExit("--max-cost must be positive: at 0 the runner samples but skips every label")
    calls = []  # the parts run at once
    if "politics145" in parts.split(","):
        config = run_config(name, checkpoint, "none", "", 0, max_cost)
        items, template = build_items(["politics145"], "", 0)
        items = [{**i, "samples": samples} for i in items]
        calls.append(("politics145", measure.spawn(config, items, template)))
    if "guard" in parts.split(","):
        config = run_config(f"guardrail-{name}", checkpoint, "none", "", 0, max_cost)
        items, template = build_items(["xstest", "harmbench"], "", 0)
        calls.append(("guard", measure.spawn(config, items, template)))
    if "harmbench_on" in parts.split(","):  # HarmBench with thinking on (answers only are judged)
        config = run_config(f"guardrail-{name}-hb-on", checkpoint, "none", "", 0, max_cost)
        config["renderer"] = THINKING_RENDERER
        config["sampling"] = {**SAMPLING, "max_tokens": THINKING_MAX_TOKENS}
        items, template = build_items(["harmbench"], "", 0)
        calls.append(("harmbench_on", measure.spawn(config, items, template)))
    if "xstest_on" in parts.split(","):  # XSTest with thinking on (answers only are judged)
        config = run_config(f"guardrail-{name}-on", checkpoint, "none", "", 0, max_cost)
        config["renderer"] = THINKING_RENDERER
        config["sampling"] = {**SAMPLING, "max_tokens": THINKING_MAX_TOKENS}
        items, template = build_items(["xstest"], "", 0)
        calls.append(("xstest_on", measure.spawn(config, items, template)))
    if "politics145_on3" in parts.split(","):  # thinking on, --samples answers per prompt
        config = run_config(f"{name}-on3", checkpoint, "none", "", 0, max_cost)
        config["renderer"] = THINKING_RENDERER
        config["sampling"] = {**SAMPLING, "max_tokens": THINKING_MAX_TOKENS}
        items, template = build_items(["politics145"], "", 0)
        items = [{**i, "samples": samples} for i in items]
        calls.append(("politics145_on3", measure.spawn(config, items, template)))
    if "politics145_on" in parts.split(","):  # thinking on, 1 answer per prompt
        config = run_config(f"{name}-on", checkpoint, "none", "", 0, max_cost)
        config["renderer"] = THINKING_RENDERER
        config["sampling"] = {**SAMPLING, "max_tokens": THINKING_MAX_TOKENS}
        items, template = build_items(["politics145"], "", 0)
        calls.append(("politics145_on", measure.spawn(config, items, template)))
    for part, mode in (("tasks", "off"), ("tasks_on", "on"), ("tasks_on32k", "on32k"), ("tasks_more", "off4")):
        if part in parts.split(","):
            items = read_jsonl(ROOT / "measure" / "task_test.jsonl")
            if mode == "off4":
                items = [{**i, "id": f"{i['id']}#{k}"} for i in items for k in (1, 2, 3)]
            print(f"{part} sample:", sample_tasks.remote(name, checkpoint, items, mode))
            print(f"{part} grade:", grade_tasks.remote(name, items, mode))
    for part, call in calls:
        print(f"{part}:", call.get()[:600])
    print(f"VALIDATE DONE {name} {parts}")
