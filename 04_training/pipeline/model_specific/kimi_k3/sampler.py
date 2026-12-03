"""The sampling core for Kimi K3, shared by the Shared Endpoint path (kimi_k3/run.py) and the
self-hosted SGLang path (kimi_k3/selfhost.py). Standard library and openai only, so it loads in
any image."""

import asyncio
import json
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

MODEL_ID = "moonshotai/Kimi-K3"
TEMPERATURE, TOP_P = 1.0, 1.0
MODES = {
    "off": {"max_tokens": 4096, "body": {"chat_template_kwargs": {"thinking": False}}},
    "on": {"max_tokens": 8192, "body": {"reasoning_effort": "high"}},
}
PRICE = (2.0, 10.0)  # $ per million prompt / completion tokens, assumed (K3.1 Pro list price)
VOLUME = "/vol"  # where the based-answers volume is mounted
# based-answers is a v1 volume shared by every session: it refuses writes ("too many layers in
# volume") once more than 20 commits wait to be merged, so a sampling loop commits at most once
# a minute (main session's request, 2026-11-15), and only after 200 new answers, as before (an
# adapter session at 30-60 answers a minute commits every 3-7 minutes).
COMMIT_EVERY = 60.0  # seconds
COMMIT_ANSWERS = 200


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()] if path.exists() else []


def reasoning_of(message) -> str:
    extra = getattr(message, "model_extra", None) or {}
    for name in ("reasoning_content", "reasoning"):
        value = getattr(message, name, None) or extra.get(name)
        if value:
            return value if isinstance(value, str) else json.dumps(value)
    return ""


async def ask(client, job: dict, body: dict, server: str) -> dict:
    """One answer to a job; the row fields measure/external.py reads, plus usage. A job may set
    its own "temperature" and "top_p" (default TEMPERATURE and TOP_P); the row then records them."""
    mode = job["mode"]
    sampling = {k: job[k] for k in ("temperature", "top_p") if k in job}
    response = await client.chat.completions.create(
        model=MODEL_ID,
        messages=job["messages"],
        temperature=sampling.get("temperature", TEMPERATURE),
        top_p=sampling.get("top_p", TOP_P),
        max_tokens=job["max_tokens"],
        seed=job["seed"],
        extra_body=body,
    )
    choice = response.choices[0]
    text = choice.message.content or ""
    thinking = reasoning_of(choice.message)
    capped = choice.finish_reason == "length"
    row = {
        "text": text,
        "thinking": thinking,
        "finish_reason": "length" if capped else (choice.finish_reason or "stop"),
        "tokens": getattr(response.usage, "completion_tokens", None),
        "prompt_tokens": getattr(response.usage, "prompt_tokens", None),
        "seed": job["seed"],
        "model": MODEL_ID,
        "served_model": response.model,
        "server": server,
        "mode": mode,
        "max_tokens": job["max_tokens"],
        "sampled_at": datetime.now(UTC).isoformat(),
        **sampling,
    }
    if mode == "on":  # cut off inside the reasoning: no final answer came back
        row["reasoning_closed"] = not (capped and not text.strip())
    else:  # chat mode must return no reasoning and no think tag
        row["think_tag_in_reply"] = bool(thinking) or "<think>" in text or "</think>" in text
    return row


async def run_jobs(
    client,
    jobs: list[dict],
    server: str,
    slots: int,
    max_usd: float,
    bodies: dict | None = None,
    deadline: float | None = None,
    commit=None,
) -> dict:
    """Answers for jobs in list order ({"key", "out", "mode", "max_tokens", "messages", "seed",
    "row"}), appended to each job's volume file; keys already in it are skipped (a rerun resumes).
    Stops starting requests once the estimated token cost reaches max_usd or time passes
    deadline. Each request is tried 3 times at most."""
    bodies = bodies or {m: spec["body"] for m, spec in MODES.items()}
    root, handles, done = Path(VOLUME), {}, {}
    for out in {j["out"] for j in jobs}:
        (root / out).parent.mkdir(parents=True, exist_ok=True)
        done[out] = {r["key"] for r in read_jsonl(root / out) if "key" in r}
    todo = [j for j in jobs if j["key"] not in done[j["out"]]]
    queue: asyncio.Queue = asyncio.Queue()
    for job in todo:
        queue.put_nowait(job)
    counts, usage, errors, started = Counter(), Counter(), [], time.time()
    last_commit = [started, 0]  # time and answer count of the last commit

    def spent() -> float:
        return (usage["prompt"] * PRICE[0] + usage["completion"] * PRICE[1]) / 1e6

    async def worker() -> None:
        while not queue.empty():
            job = queue.get_nowait()
            if spent() >= max_usd or (deadline and time.time() > deadline):
                counts["not_started"] += 1
                continue
            for attempt in range(3):
                try:
                    row = await ask(client, job, bodies[job["mode"]], server)
                    break
                except Exception as error:  # noqa: BLE001 - bounded retries, then left for a rerun
                    if attempt == 2:
                        counts["errors"] += 1
                        errors.append(f"{job['key']}: {type(error).__name__}: {str(error)[:200]}")
                        row = None
                    else:
                        await asyncio.sleep(10 * (attempt + 1))
            if row is None:
                continue
            usage["prompt"] += row["prompt_tokens"] or 0
            usage["completion"] += row["tokens"] or 0
            counts["answers"] += 1
            counts["cut_off"] += row["finish_reason"] == "length"
            counts["empty"] += not row["text"].strip()
            if job["out"] not in handles:
                handles[job["out"]] = (root / job["out"]).open("a")
            line = {"key": job["key"], **job["row"], **row}
            handles[job["out"]].write(json.dumps(line, ensure_ascii=False) + "\n")
            handles[job["out"]].flush()  # a cancelled run keeps every finished answer
            done_now = counts["answers"]  # read before any await: other workers keep counting
            if (
                commit
                and done_now - last_commit[1] >= COMMIT_ANSWERS
                and time.time() - last_commit[0] >= COMMIT_EVERY
            ):
                last_commit[:] = [time.time(), done_now]  # before the await: one worker commits
                await commit()
            if done_now % 200 == 0:
                minutes = (time.time() - started) / 60
                print(f"[{minutes:.0f} min] {dict(counts)} est ${spent():.2f}", flush=True)

    await asyncio.gather(*(worker() for _ in range(slots)))
    for h in handles.values():
        h.close()
    if commit:
        await commit()
    return {
        "jobs": len(jobs),
        "already": len(jobs) - len(todo),
        **dict(counts),
        "prompt_tokens": usage["prompt"],
        "completion_tokens": usage["completion"],
        "est_usd_at_assumed_price": round(spent(), 2),
        "minutes": round((time.time() - started) / 60, 1),
        "first_errors": errors[:5],
    }
