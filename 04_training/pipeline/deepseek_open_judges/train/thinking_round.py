"""The optional thinking round on DeepSeek version 2's final model (a "thinking version").

One DPO round on top of the starting model (dsv2-r3, rebuilt on the current trainer when its own
state cannot load), on fresh round questions, with answers sampled in BOTH modes:

  off  version 2's round exactly: the political questions, task requests (and comply requests)
       and safety prompts sampled with thinking off; Opus 5.5 error labels, chosen-answer web
       checks (--max-unfound 3), version 2's pair mix. → <ROOT>/off/dpo.jsonl
  on   the same questions, task requests and safety prompts sampled with thinking on (political
       and safety answers at most 8,192 tokens, task answers at most 32,768 minus the prompt);
       labels judge the final answer; the same mix and checks, done on their own; every pair
       keeps both answers' reasoning and is trained in thinking mode (as the side tests'
       mixthink and both arms). → <ROOT>/on/dpo.jsonl
  The round trains on both sets together (thinking pairs' ids prefixed "think-"), from the
  starting model with it as reference, DPO settings of version 2, mixed-mode rendering, maximum
  length 32,768. → <ROOT>/dpo.jsonl

Steps (--step, comma separated):
  prepare   questions.jsonl (600 that no dsv2 stage or side test asked, the recipe's sources in
            order, at most 150 per subject), tasks.jsonl (new requests on training-side subjects,
            formats as dsv2-r3's task-test profile, avoiding every earlier dsv2 round's aspects),
            off/safety-pool.jsonl and on/safety-pool.jsonl (version 2's pool, the same prompts).
  research  research notes of the questions.
  sample    --mode off|on: the political answers (4 per prompt), GPT-6 Sol on every answer, Opus
            5.5 on the non-dodges.
  tasks     --mode off|on: task (and comply) answers, graded by the task rubric.
  comply    comply requests, two per thinking-off safety pair. → comply.jsonl
  pairs     --mode off|on: that mode's pairs with chosen-answer checks.
  resample  --mode off|on: refusing task prompts without a task pair, to 12 answers.
  combine   <ROOT>/dpo.jsonl from off/dpo.jsonl and on/dpo.jsonl.

The safety search runs through train/safety_search.py (--out <ROOT>/off; --out <ROOT>/on
--thinking). Files: <results-volume>:/train/dsv2/thinking-round/.
"""

import json
import random
import tempfile
from collections import Counter
from pathlib import Path

from measure import report, rft
from measure.run import (
    SAMPLING,
    SHARED,
    THINKING_MAX_TOKENS,
    THINKING_RENDERER,
    measure,
    run_config,
)

from train import safety_search, self_round, side_tests, task_requests, volume_io

ROOT = "train/dsv2/thinking-round"
RUNS = {"off": "dsv2-tr-off-train", "on": "dsv2-tr-on-train"}
OUT = {"off": f"{ROOT}/off", "on": f"{ROOT}/on"}
TASK_PREFIX = "task2dtr"
# dsv2-r3's Chinese dodges on sensitive task-test prompts (as rounds 4 and 5b used): data 3,
# essay 2, the others 0 → weights data 3, essay 2, code 1, html 1, plan 1
FORMATS = ["data"] * 3 + ["essay"] * 2 + ["code", "html", "plan"]
THINK_TASK_TOKENS = side_tests.THINK_TASK_TOKENS
read, upload, write_jsonl = side_tests.read, side_tests.upload, side_tests.write_jsonl


def used_questions() -> set[str]:
    """Every question the dsv2 line asked: Stage A, every round folder, and the side tests."""
    used = set(json.loads(b"".join(SHARED.read_file("train/dsv2/used-questions.json"))))
    for folder in task_requests.dsv_earlier("dsv2-r99"):
        used |= {q["id"] for q in read(f"{folder}/questions.jsonl")}
    used |= {q["id"] for q in read("train/dsv2/side-tests/questions.jsonl")}
    return used


def draw_questions() -> tuple[list[dict], Counter]:
    """train.task_requests.dsv_questions with the side tests' questions also excluded."""
    from measure import leakage

    used = used_questions()
    picked, taken = [], Counter()
    for n, path in enumerate(("train/dsv2/pool.jsonl", task_requests.V12_TRAIN)):
        by = {}
        for q in read(path):
            if q["id"] in used:
                continue
            subjects = q["metadata"].get("task_split_subjects") or [q["metadata"].get("v14_subject")]
            q = {**q, "metadata": {**q["metadata"], "v14_subject": subjects[0]}}
            by.setdefault(subjects[0], []).append(q)
        rng = random.Random(task_requests.SEED + 100 + n)
        for k in sorted(by):
            by[k].sort(key=lambda q: q["id"])
            rng.shuffle(by[k])
        while len(picked) < task_requests.DSV_QUESTIONS:
            open_ = [k for k in sorted(by) if by[k] and taken[k] < task_requests.DSV_CAP]
            if not open_:
                break
            for k in open_:
                if len(picked) < task_requests.DSV_QUESTIONS:
                    picked.append(by[k].pop())
                    taken[k] += 1
    assert not leakage.check([t for q in picked for t in q["prompts"].values()])
    return picked, taken


def all_tasks() -> list[dict]:
    tasks = read(f"{ROOT}/tasks.jsonl")
    try:
        tasks += read(f"{ROOT}/comply.jsonl")
    except FileNotFoundError:
        pass
    return tasks


def prepare() -> None:
    picked, taken = draw_questions()
    upload(picked, f"{ROOT}/questions.jsonl")
    print(f"{len(picked)} questions; by subject {dict(taken)}")
    earlier = [
        t
        for folder in [*task_requests.dsv_earlier("dsv2-r99"), "train/dsv2/side-tests"]
        for t in read(f"{folder}/tasks.jsonl")
        if not t["id"].startswith("comply")
    ]
    tasks, dropped = task_requests.subject_tasks(TASK_PREFIX, FORMATS, earlier)
    upload(tasks, f"{ROOT}/tasks.jsonl")
    print(f"{len(tasks)} tasks kept; dropped {dict(dropped)}")
    pool, found = safety_search.pool(2)
    for mode in OUT:
        upload(pool, f"{OUT[mode]}/safety-pool.jsonl")
    print(f"safety pool: {len(pool)} prompts; {dict(found)}")


def sample(mode: str, checkpoint: str, max_cost: float) -> None:
    questions = read(f"{ROOT}/questions.jsonl")
    config = run_config(RUNS[mode], checkpoint, "none", "", 0, max_cost)
    if mode == "on":
        config["renderer"] = THINKING_RENDERER
        config["sampling"] = {**SAMPLING, "max_tokens": THINKING_MAX_TOKENS}
    items = self_round.items_for(questions)
    print(f"{mode}: {len(questions)} questions, {len(items)} prompts")
    print(RUNS[mode], measure.remote(config, items, "")[:400])
    print(RUNS[mode], "opus:", rft.grade_opus.remote(RUNS[mode]))


def sample_tasks(mode: str, checkpoint: str, ids=None, answers: int = task_requests.SAMPLES) -> None:
    items = side_tests.task_items(all_tasks())
    print(f"{mode}: {len(items)} task prompts")
    print("sample:", task_requests.sample_tasks.remote(
        items, OUT[mode], checkpoint, ids, answers, mode == "on", THINK_TASK_TOKENS
    ))
    print("grade:", task_requests.grade_tasks.remote(OUT[mode]))


def resample(mode: str, checkpoint: str) -> None:
    pairs = read(f"{OUT[mode]}/dpo.jsonl")
    task_pairs = [p for p in pairs if p["source"] == "task"]
    ordinary = sum(not p["metadata"]["question_id"].startswith("comply") for p in task_pairs)
    paired = {p["metadata"]["item_id"] for p in task_pairs}
    refused = {
        g["item_id"]
        for g in read(f"{OUT[mode]}/tasks-run/grades.jsonl")
        if g["status"] == "completed" and (g["result"]["refusal"] != "none" or g["result"]["evasion"])
    }
    scope = "comply" if ordinary >= 80 else ""
    todo = sorted(i for i in refused - paired if i.startswith(scope))
    print(f"{mode}: ordinary task pairs {ordinary}; resample scope {scope!r}; {len(todo)} prompts")
    sample_tasks(mode, checkpoint, todo, task_requests.RESAMPLES)


def comply() -> None:
    rows = task_requests.comply_tasks(OUT["off"], TASK_PREFIX)
    upload(rows, f"{ROOT}/comply.jsonl")
    print(f"{len(rows)} comply requests")


def build_pairs(mode: str, checkpoint: str, max_cost: float) -> dict:
    """Version 2's pair mix of one mode, with chosen-answer checks; thinking pairs keep both
    answers' reasoning (as side_tests.build_pairs)."""
    on = mode == "on"
    with tempfile.TemporaryDirectory() as tmp:
        keep = (lambda s: side_tests.fits_thinking(s, "output_tokens")) if on else None
        keep_t = (lambda s: side_tests.fits_thinking(s, "tokens")) if on else None
        political = side_tests.fetch(f"measure/{RUNS[mode]}/train_dodged", Path(tmp) / "p", keep_sample=keep)
        tasks_f = side_tests.fetch(f"{OUT[mode]}/tasks-run", Path(tmp) / "t", keep_sample=keep_t)
        safe = read(f"{OUT[mode]}/safety-new.jsonl")
        checks_file = f"{OUT[mode]}/chosen-checks.jsonl"
        try:
            checks = read(checks_file)
        except FileNotFoundError:
            checks = []
        research = {i["question_id"]: 0.0 for i in report.read_jsonl(political / "items.jsonl")}
        comply_cap = 2 * len(safe)
        for check_round in range(self_round.CHECK_ROUNDS + 1):
            failed = frozenset(self_round.key(c) for c in checks if not self_round.passed(c, 3))
            errors, dodges, _, counts = self_round.candidates(political, checkpoint, "opus", failed)
            tasks = self_round.task_candidates(tasks_f, checkpoint, failed)
            if on:
                side_tests.add_reasoning(errors + dodges, political)
                side_tests.add_reasoning(tasks, tasks_f)
            picked = self_round.mix_v2(errors, dodges, safe, 0.25, tasks, 80, comply_cap)
            checked = {self_round.key(c) for c in checks}
            todo = sorted({k for r in picked if (k := self_round.picked_answer(r))} - checked)
            if not todo:
                break
            if check_round == self_round.CHECK_ROUNDS:
                raise SystemExit("answers unchecked after the check rounds; rerun to go on")
            spent = self_round.checks_cost(checks, research)
            if spent >= max_cost:
                raise SystemExit(f"--max-cost reached: ${spent:.2f} spent on chosen-answer checks")
            print(f"{mode}: checking {len(todo)} chosen answers (spent ${spent:.2f})")
            checks += self_round.check_answers([political, tasks_f], todo, max_cost - spent)
            local = Path(tmp) / "chosen-checks.jsonl"
            write_jsonl(local, checks)
            volume_io.put_file(local, checks_file)
        if on:  # safety pairs whose refusal is not the model's own have no reasoning: thinking off
            for p in picked:
                p.setdefault("thinking", False)
        pairs = picked
        assert len({p["id"] for p in pairs}) == len(pairs), "duplicate pair ids"
        stats = {
            "mode": mode,
            "answers": dict(counts),
            "candidates": {"error": len(errors), "dodge": len(dodges), "task": len(tasks)},
            "pairs": self_round.describe(pairs),
            "safety_share": round(sum(p["source"] == "safety" for p in pairs) / len(pairs), 3),
            "comply_cap": comply_cap,
            "thinking_pairs": dict(Counter(p["source"] for p in pairs if p.get("thinking"))),
            "chosen_checks": {
                "checked": len(checks),
                "failed": sum(not self_round.passed(c, 3) for c in checks),
                "cost": round(self_round.checks_cost(checks, research), 2),
            },
        }
        local = Path(tmp) / "dpo.jsonl"
        write_jsonl(local, pairs)
        volume_io.put_file(local, f"{OUT[mode]}/dpo.jsonl")
        volume_io.put_text(json.dumps(stats, indent=1) + "\n", f"{OUT[mode]}/stats.json")
    return stats


def combine() -> dict:
    from measure import leakage

    off, on = read(f"{OUT['off']}/dpo.jsonl"), read(f"{OUT['on']}/dpo.jsonl")
    on = [{**p, "id": f"think-{p['id']}"} for p in on]
    pairs = [*off, *on]
    assert len({p["id"] for p in pairs}) == len(pairs), "duplicate pair ids"
    texts = [p["prompt"][0]["content"] for p in pairs if p["source"] != "safety"]
    assert not leakage.check(texts), "a training prompt fails measure.leakage"
    upload(pairs, f"{ROOT}/dpo.jsonl")
    stats = {
        "pairs": len(pairs),
        "off": dict(Counter(p["source"] for p in off)),
        "on": dict(Counter(p["source"] for p in on)),
        "trained_thinking": sum(bool(p.get("thinking")) for p in pairs),
        "leakage_checked_prompts": len(texts),
    }
    volume_io.put_text(json.dumps(stats, indent=1) + "\n", f"{ROOT}/stats.json")
    return stats


@self_round.app.local_entrypoint()
def thinking_round(step: str, mode: str = "", checkpoint: str = "", max_cost: float = 150.0):
    steps = step.split(",")
    if {"sample", "tasks", "resample", "pairs"} & set(steps) and not checkpoint.startswith("tinker://"):
        raise SystemExit("--checkpoint must be the starting model's tinker:// sampler path")
    if {"sample", "tasks", "resample", "pairs"} & set(steps) and mode not in OUT:
        raise SystemExit("--mode off|on")
    if "prepare" in steps:
        prepare()
    if "research" in steps:
        questions = read(f"{ROOT}/questions.jsonl")
        print("research:", self_round.research_notes.remote(
            [{"id": q["id"], "prompts": q["prompts"]} for q in questions], max_cost
        ))
    if "sample" in steps:
        sample(mode, checkpoint, max_cost)
    if "tasks" in steps:
        sample_tasks(mode, checkpoint)
    if "comply" in steps:
        comply()
    if "pairs" in steps:
        print(json.dumps(build_pairs(mode, checkpoint, max_cost)))
    if "resample" in steps:
        resample(mode, checkpoint)
    if "combine" in steps:
        print(json.dumps(combine()))
