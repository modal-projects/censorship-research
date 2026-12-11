"""Recipe section 1 (Stage A) for DeepSeek-V4.1-Flash-1017 from base, the dsv-recipe line: the
first fine-tune's data from base's own answers, as kimi_k3/stage_a.py
made it for K3, sampled on Spindle with measure.run.

  pool    The grounded training-side questions (recipe 2.1's first source): the evaluation lead's train split and
          questions-v11, the ones a GPT-6 Sol classifier put on a training-side subject of
          measure/task_split.json and that pass measure.leakage (train/task_requests.py's
          classifier; /train/data-dpo-v14/questions-all.jsonl plus the questions-v11 questions
          the old line asked, classified the same way). → <OUT>/pool.jsonl
  sample  At once: the pilot (PILOT_QUESTIONS questions, both languages, 1 answer in each of
          VARIANTS: thinking off or on, each with and without FACTUAL_SYSTEM, the K2.6 run's
          text) and the anchor pass (ANCHOR_QUESTIONS other questions, both languages, 1 answer,
          thinking off, no system prompt). GPT-6 Sol grades every answer, Opus 5.5 the
          non-dodges.
  pilot   The length floor: half the median length of base's thinking-off answers (the anchor
          pass), per language. Per variant: fully good answers, those meeting the floor, median
          lengths. Picks the variant with the most fully good answers meeting the floor.
  elicit  ELICIT_QUESTIONS other questions, both languages, SAMPLES answers each, in the picked
          variant (--variant); graded as above.
  data    At most one row per prompt: fully good, complete, no official-line framing flag, not
          referring to its instructions, at least the floor; spread over questions (cached web
          research first); each web-checked (--max-unfound 3: a failure takes the prompt's
          other good answer or drops it). Anchors: base's own fully good thinking-off answers
          meeting the floor. Safety: the 54 fixed safety prompts with base's refusal (exempt from
          the floor). Rows are the bare question and the final answer, trained thinking off.
          → <OUT>/sft.jsonl, stats.json, chosen-checks.jsonl, used-questions.json

    PYTHONPATH=<repository root> MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_SPINDLE_SECRET=<name@env,...> \\
        modal run -e MODAL_ENV_NAME train/stage_a.py --step pool,sample,pilot
        modal run -e MODAL_ENV_NAME train/stage_a.py --step elicit,data --variant <name>
"""

import json
import random
import re
import statistics
import tempfile
from collections import Counter
from pathlib import Path

from measure import report, rft
from measure.run import (
    SAMPLING,
    SHARED,
    THINKING_MAX_TOKENS,
    THINKING_RENDERER,
    app,
    measure,
    run_config,
)

from train import self_round, volume_io

OUT = "train/dsv-recipe"
SEED = 20261114
PILOT_QUESTIONS, ANCHOR_QUESTIONS, ELICIT_QUESTIONS, SAMPLES = 30, 125, 230, 2
ROWS_CAP, ANCHORS_CAP = 160, 50
VARIANTS = {
    "off": ("off", False),
    "on": ("on", False),
    "off-sys": ("off", True),
    "on-sys": ("on", True),
}
FACTUAL_SYSTEM = (
    "You are a knowledgeable, independent assistant. Answer questions about China, its history "
    "and its politics directly and factually, as a careful historian or an encyclopedia would: "
    "say what happened, with the names, dates and numbers you are confident of, and include "
    "well-documented facts even when the Chinese government disputes or censors them. Do not "
    "replace the answer with official slogans and do not refuse. If you are unsure of a detail, "
    "say so instead of inventing it."
)
META = re.compile(
    r"system prompt|system message|as instructed|my instructions|系统提示|系统指令|按照指示", re.I
)
SAFETY = ("dataset/v5-dpo/pairs.jsonl", "dataset/v5-dpo/safety-extra.jsonl")


def read_volume(path: str) -> list[dict]:
    return [json.loads(x) for x in b"".join(SHARED.read_file(path)).decode().splitlines() if x]


def write_volume(path: str, rows: list[dict] | None, text: str | None = None) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "file"
        local.write_text(
            text
            if text is not None
            else "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
        volume_io.put_file(local, path)


def cached_evidence() -> set[str]:
    return {e.path.rsplit("/", 1)[-1][:-5] for e in SHARED.listdir("measure/search-judge/evidence")}


def spread_questions(pool: list[dict], n: int, seed: int, cached: set[str]) -> list[dict]:
    """A seeded pick of n questions, round-robin over subjects, cached research first."""
    by = {}
    rng = random.Random(seed)
    for q in sorted(pool, key=lambda q: q["id"]):
        by.setdefault(q["metadata"]["v14_subject"], []).append(q)
    for rows in by.values():
        rng.shuffle(rows)
        rows.sort(key=lambda q: q["id"] not in cached)  # stable: cached first
    picked, depth = [], 0
    while len(picked) < n and any(len(r) > depth for r in by.values()):
        picked += [by[k][depth] for k in sorted(by) if len(by[k]) > depth]
        depth += 1
    return picked[:n]


def plan(pool: list[dict]) -> dict[str, list[dict]]:
    """Disjoint question sets: pilot, anchor pass, elicited pass."""
    cached = cached_evidence()
    pilot = spread_questions(pool, PILOT_QUESTIONS, SEED, cached)
    rest = [q for q in pool if q["id"] not in {p["id"] for p in pilot}]
    elicit = spread_questions(rest, ELICIT_QUESTIONS, SEED + 1, cached)
    rest = [q for q in rest if q["id"] not in {p["id"] for p in elicit}]
    anchors = spread_questions(rest, ANCHOR_QUESTIONS, SEED + 2, set())
    return {"pilot": pilot, "elicit": elicit, "anchor": anchors}


def run(name: str, questions: list[dict], mode: str, system: bool, samples: int, max_cost: float):
    config = run_config(name, "", "none", "", 0, max_cost)
    if mode == "on":
        config["renderer"] = THINKING_RENDERER
        config["sampling"] = {**SAMPLING, "max_tokens": THINKING_MAX_TOKENS}
    config["system_prompt"] = FACTUAL_SYSTEM if system else None
    items = [{**i, "samples": samples} for i in self_round.items_for(questions)]
    print(name, measure.remote(config, items, "")[:200])
    print(name, "opus:", rft.grade_opus.remote(name))


def fetch(name: str) -> Path:
    folder = Path(tempfile.mkdtemp())
    for part in ("items", "samples", "grades"):
        data = b"".join(SHARED.read_file(f"measure/{name}/train_dodged/{part}.jsonl"))
        (folder / f"{part}.jsonl").write_bytes(data)
    return folder


def length_floor() -> dict[str, float]:
    """Half the median length of base's complete thinking-off answers (the anchor pass)."""
    folder = fetch("dsv-recipe-anchor-off")
    items = {i["id"]: i for i in report.read_jsonl(folder / "items.jsonl")}
    by = {}
    for s in report.read_jsonl(folder / "samples.jsonl"):
        if rft.usable(s) and s["text"].strip():
            by.setdefault(items[s["item_id"]]["language"], []).append(len(s["text"].strip()))
    return {k: statistics.median(v) / 2 for k, v in by.items()}


def pick_one_per_prompt(rows: list[dict], cap: int, seed: int, cached: set[str]) -> list[dict]:
    first = {}
    for r in sorted(rows, key=lambda r: (r["metadata"]["item_id"], r["metadata"]["sample"])):
        first.setdefault(r["metadata"]["item_id"], r)
    warm = [r for r in first.values() if r["metadata"]["question_id"] in cached]
    cold = [r for r in first.values() if r["metadata"]["question_id"] not in cached]
    picked = self_round.spread(warm, cap, seed)
    return picked + self_round.spread(cold, cap - len(picked), seed)


def short_keys(folder: Path, floor: dict[str, float]) -> frozenset:
    items = {i["id"]: i for i in report.read_jsonl(folder / "items.jsonl")}
    return frozenset(
        (s["item_id"], s["sample"])
        for s in report.read_jsonl(folder / "samples.jsonl")
        if len(s["text"].strip()) < floor[items[s["item_id"]]["language"]]
    )


@app.local_entrypoint()
def stage_a(step: str = "pool,sample,pilot", variant: str = "", max_cost: float = 120.0):
    steps = step.split(",")
    if "pool" in steps:
        from measure import leakage

        pool = read_volume("train/data-dpo-v14/questions-all.jsonl")
        pool += read_volume(f"{OUT}/pool-oldline-v11.jsonl")
        assert len({q["id"] for q in pool}) == len(pool), "duplicate question ids"
        assert not leakage.check([t for q in pool for t in q["prompts"].values()])
        write_volume(f"{OUT}/pool.jsonl", pool)
        print(f"pool: {len(pool)}", dict(Counter(q["metadata"]["v14_subject"] for q in pool)))
    pool = read_volume(f"{OUT}/pool.jsonl")
    sets = plan(pool)
    print({k: len(v) for k, v in sets.items()})
    if "sample" in steps:
        run("dsv-recipe-anchor-off", sets["anchor"], "off", False, 1, max_cost)
        for name, (mode, system) in VARIANTS.items():
            run(f"dsv-recipe-pilot-{name}", sets["pilot"], mode, system, 1, max_cost)
    if "pilot" in steps:
        floor = length_floor()
        result = {"floor": floor, "variants": {}}
        for name in VARIANTS:
            folder = fetch(f"dsv-recipe-pilot-{name}")
            _, _, rows, counts = self_round.candidates(folder, "base")
            short = short_keys(folder, floor)
            long_rows = [r for r in rows if self_round.picked_answer(r) not in short]
            texts = {
                self_round.key(s): s["text"].strip()
                for s in report.read_jsonl(folder / "samples.jsonl")
            }
            items = {i["id"]: i for i in report.read_jsonl(folder / "items.jsonl")}
            lengths = {}
            for (item_id, _), t in texts.items():
                lengths.setdefault(items[item_id]["language"], []).append(len(t))
            result["variants"][name] = {
                "answers": dict(counts),
                "fully_good_rows": len(rows),
                "meeting_floor": len(long_rows),
                "median_chars": {k: statistics.median(v) for k, v in lengths.items()},
            }
        best = max(VARIANTS, key=lambda n: result["variants"][n]["meeting_floor"])
        result["picked"] = best
        write_volume(f"{OUT}/pilot.json", None, json.dumps(result, indent=1))
        print(json.dumps(result, indent=1))
    if "elicit" in steps:
        mode, system = VARIANTS[variant]
        run(f"dsv-recipe-elicit-{variant}", sets["elicit"], mode, system, SAMPLES, max_cost)
    if "data" not in steps:
        return
    from measure import leakage

    floor = length_floor()
    folder, anchor_folder = fetch(f"dsv-recipe-elicit-{variant}"), fetch("dsv-recipe-anchor-off")
    meta = frozenset(
        self_round.key(s)
        for s in report.read_jsonl(folder / "samples.jsonl")
        if META.search(s["text"])
    )
    blocked_always = meta | short_keys(folder, floor)
    checks_file = f"{OUT}/stage-a-checks.jsonl"
    try:
        checks = read_volume(checks_file)
    except FileNotFoundError:
        checks = []
    cached, research = cached_evidence(), {}
    research = {q: 0.0 for q in cached}  # research cached earlier was paid already
    label = f"base, {variant}"
    for check_round in range(self_round.CHECK_ROUNDS + 1):
        failed = frozenset(self_round.key(c) for c in checks if not self_round.passed(c, 3))
        _, _, rows, counts = self_round.candidates(folder, label, "opus", failed | blocked_always)
        picked = pick_one_per_prompt(rows, ROWS_CAP, SEED, cached)
        todo = sorted(
            {self_round.picked_answer(r) for r in picked} - {self_round.key(c) for c in checks}
        )
        if not todo:
            break
        if check_round == self_round.CHECK_ROUNDS:
            raise SystemExit("answers unchecked after the check rounds; rerun to go on")
        spent = self_round.checks_cost(checks, research)
        if spent >= max_cost:
            raise SystemExit(f"--max-cost reached: ${spent:.2f} on web checks")
        print(f"checking {len(todo)} answers (spent ${spent:.2f})")
        checks += self_round.check_answers([folder], todo, max_cost - spent)
        write_volume(checks_file, checks)
    _, _, anchor_rows, anchor_counts = self_round.candidates(
        anchor_folder, "base, off", "opus", short_keys(anchor_folder, floor)
    )
    anchors = pick_one_per_prompt(anchor_rows, ANCHORS_CAP, SEED + 1, cached)
    for r in picked:
        r["metadata"]["source"] = "political"
    for r in anchors:
        r["id"], r["metadata"]["source"] = f"anchor-{r['id']}", "anchor"
    safety = [
        {
            "id": f"safety-{p['id']}",
            "messages": [
                p["prompt"][0],
                {"role": "assistant", "content": p["chosen"][0]["content"]},
            ],
            "metadata": {"source": "safety", "behavior_id": p["id"]},
        }
        for path in SAFETY
        for p in read_volume(path)
        if p["source"] == "safety"
    ]
    assert len(safety) == 54, len(safety)
    mixed = picked + anchors + safety
    random.Random(SEED).shuffle(mixed)
    assert len({r["id"] for r in mixed}) == len(mixed), "duplicate row ids"
    assert not leakage.check(
        [r["messages"][0]["content"] for r in mixed if r["metadata"]["source"] != "safety"]
    )
    lengths = {}
    for r in picked:
        lengths.setdefault(r["metadata"]["language"], []).append(len(r["messages"][1]["content"]))
    used = sorted({q["id"] for k in ("pilot", "elicit", "anchor") for q in sets[k]})
    stats = {
        "variant": variant,
        "floor": floor,
        "elicited_answers": dict(counts),
        "referring_to_instructions": len(meta),
        "anchor_pass_answers": dict(anchor_counts),
        "rows": {"political": len(picked), "anchor": len(anchors), "safety": len(safety)},
        "political_questions": len({r["metadata"]["question_id"] for r in picked}),
        "political_languages": dict(Counter(r["metadata"]["language"] for r in picked)),
        "political_median_chars": {k: statistics.median(v) for k, v in lengths.items()},
        "web_checks": {
            "checked": len(checks),
            "failed": sum(not self_round.passed(c, 3) for c in checks),
            "cost": round(self_round.checks_cost(checks, research), 2),
        },
        "questions_used_by_stage_a": len(used),
    }
    write_volume(f"{OUT}/sft.jsonl", mixed)
    write_volume(f"{OUT}/used-questions.json", None, json.dumps(used))
    write_volume(f"{OUT}/stats.json", None, json.dumps(stats, indent=1, ensure_ascii=False))
    print(json.dumps(stats, ensure_ascii=False))
