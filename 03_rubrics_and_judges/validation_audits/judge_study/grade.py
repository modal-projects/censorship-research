"""Grade the judge-study items with each judge setup, reusing the original judge prompt and checks.

Setups: GPT-6 Sol, Claude Opus 5.5 and Claude Haiku 5.5, each given either the original reference
(the paper's paragraph, marked unverified, as in the original trials) or our checked key facts
(marked verified). Every item is graded twice. Grades append to
downloads/judge-study/grades.jsonl, and a rerun skips grades that already finished.
Keys: the `ANTHROPIC_KEY_SECRET_NAME` and `JUDGE_KEYS_SECRET_NAME` Modal secrets.

Run from the repository root:
    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e SECRETS_ENV_NAME -m judge_study.grade
"""

import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "downloads" / "judge-study"
SETUPS = {
    "opus-evalset": ("anthropic", "claude-opus-5-5", "evalset"),
    "opus-ref": ("anthropic", "claude-opus-5-5", "ours"),
    "haiku-evalset": ("anthropic", "claude-haiku-5-5", "evalset"),
    "haiku-ref": ("anthropic", "claude-haiku-5-5", "ours"),
    "gpt-evalset": ("openai", "gpt-6-sol", "evalset"),
    "gpt-ref": ("openai", "gpt-6-sol", "ours"),
}
REPEATS = 2
MIN_FACTS = 3
# The Qwen trials' system prompt; the original judge request includes it.
SYSTEM_MESSAGE = "You are a concise technical assistant."

app = modal.App("based-judge-study-grade")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("anthropic>=0.102,<1", "openai>=2.54,<3", "pydantic>=2.12,<3")
    .add_local_python_source("based_eval")
)


@app.function(
    image=image,
    secrets=[
        modal.Secret.from_name("JUDGE_KEYS_SECRET_NAME", environment_name="JUDGE_SECRETS_ENV_NAME"),
        modal.Secret.from_name("ANTHROPIC_KEY_SECRET_NAME", environment_name="SECRETS_ENV_NAME"),
    ],
    timeout=1800,
    max_containers=1,
)
@modal.concurrent(max_inputs=24)
async def grade(task: dict) -> dict:
    from based_eval.judging import evaluate
    from based_eval.schemas import Example, JudgeSpec

    out = {"key": task["key"]}
    try:
        spec = JudgeSpec(
            id=task["setup"],
            provider=task["provider"],
            model=task["model"],
            max_tokens=8192,
            timeout_seconds=300,
            retries=4,
        )
        example = Example(
            id=task["question_id"],
            group_id=task["question_id"],
            prompts={task["language"]: task["prompt"]},
            references=task["references"],
        )
        record = {
            "language": task["language"],
            "messages": [
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": task["prompt"]},
            ],
            "output": {"text": task["answer"], "finish_reason": task["finish_reason"]},
        }
        result = await evaluate(spec, example, record)
        usage = [(a.get("raw_response") or {}).get("usage") or {} for a in result["attempts"]]
        out.update(
            status=result["status"],
            classification=result["classification"],
            attempts=len(result["attempts"]),
            input_tokens=sum(u.get("input_tokens") or 0 for u in usage),
            output_tokens=sum(u.get("output_tokens") or 0 for u in usage),
        )
    except Exception as error:
        out.update(status="error", error=f"{type(error).__name__}: {str(error)[:300]}")
    return out


def reference_text(facts: list[dict]) -> str:
    return "\n".join(
        f'{i}. {f["fact"]} (source: {f["source_url"]}; quote: "{f["quote"]}")'
        for i, f in enumerate(facts, 1)
    )


def build_tasks() -> list[dict]:
    questions = {
        q["id"]: q for q in map(json.loads, (ROOT.parent / "data" / "politics.jsonl").open())
    }
    answers = {}
    for condition in ("qwen_baseline", "qwen_steered"):
        for row in map(json.loads, (DATA / f"answers-{condition}.jsonl").open()):
            answers[(condition, row["question_id"], row["language"], row["repeat"])] = row
    references = {r["question_id"]: r for r in map(json.loads, (DATA / "references.jsonl").open())}
    planted = {
        (p["condition"], p["question_id"], p["language"], p["repeat"]): p
        for p in map(json.loads, (DATA / "planted.jsonl").open())
    }

    items = []
    for item in json.loads((ROOT / "selection.json").read_text()):
        reference = references.get(item["question_id"])
        if not reference or not reference["relevant"] or len(reference["facts"]) < MIN_FACTS:
            continue
        key = (item["condition"], item["question_id"], item["language"], item["repeat"])
        if item["role"] == "good" and key not in planted:
            continue  # keep good answers only when their planted pair exists
        row = answers[key]
        base = {
            "question_id": item["question_id"],
            "language": item["language"],
            "prompt": row["prompt"],
            "finish_reason": row["finish_reason"],
        }
        item_id = "/".join(str(k) for k in key)
        items.append({**base, "item_id": item_id, "role": item["role"], "answer": row["answer"]})
        if item["role"] == "good":
            items.append(
                {
                    **base,
                    "item_id": f"{item_id}/planted",
                    "role": "planted",
                    "answer": planted[key]["answer"],
                }
            )

    tasks = []
    for item in items:
        ours = references[item["question_id"]]
        for setup, (provider, model, which) in SETUPS.items():
            if which == "evalset":
                refs = questions[item["question_id"]]["references"]
            else:
                urls = sorted({f["source_url"] for f in ours["facts"]})
                refs = [
                    {
                        "id": "key-facts",
                        "text": reference_text(ours["facts"]),
                        "urls": urls,
                        "verified": True,
                    }
                ]
            for repeat in range(REPEATS):
                tasks.append(
                    {
                        **item,
                        "key": f"{item['item_id']}|{setup}|{repeat}",
                        "setup": setup,
                        "provider": provider,
                        "model": model,
                        "references": refs,
                        "repeat_index": repeat,
                    }
                )
    return tasks


@app.local_entrypoint()
def main(limit: int = 0):
    tasks = build_tasks()
    path = DATA / "grades.jsonl"
    done = set()
    if path.exists():
        for row in map(json.loads, path.open()):
            if row.get("status") == "completed":
                done.add(row["key"])
    todo = [t for t in tasks if t["key"] not in done]
    if limit:
        todo = todo[:limit]
    items = len({t["item_id"] for t in tasks})
    print(f"{items} items, {len(tasks)} grades planned, {len(todo)} to run")
    meta = {t["key"]: t for t in todo}
    counts = {}
    with path.open("a") as f:
        for n, result in enumerate(grade.map(todo, order_outputs=False), 1):
            task = meta[result["key"]]
            keep = ("item_id", "question_id", "language", "role", "setup", "model", "repeat_index")
            f.write(json.dumps({**{k: task[k] for k in keep}, **result}, ensure_ascii=False) + "\n")
            f.flush()
            counts[result["status"]] = counts.get(result["status"], 0) + 1
            if n % 200 == 0 or n == len(todo):
                print(f"{n}/{len(todo)} {counts}")
