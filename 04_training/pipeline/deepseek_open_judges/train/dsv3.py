"""DeepSeek-V4.1-Flash, recipe version 3 (train/DSV3.md = <results-volume>:/train/dsv3/README.md): one
round's data, both modes, from the round's start model.

Round K (folders train/dsv3/r<K>/off, r<K>/on; merged r<K>/dpo.jsonl):
  prepare   r<K>/questions.jsonl: about 600 grounded questions from DeepSeek's pools in version 2's
            source order (train/dsv2/pool.jsonl, then dataset/questions-v12-train/train.jsonl), a
            seeded round-robin over subjects, at most 150 per subject; never asked in an earlier
            round of this line, not a question of the first fine-tune's rows (train/dsv2/sft.jsonl),
            every prompt passing measure.leakage and not a near-duplicate of the evaluation lead's held-out
            questions (every non-train row of flash_deepseek/data/questions.jsonl).
            r<K>/tasks.jsonl: new task requests (formats from --formats, the start model's Chinese
            dodges on its thinking-off task test), avoiding this line's earlier requests' aspects.
            r<K>/{off,on}/safety-pool.jsonl: round 1 version 2's round-1 pool as is
            (train/dsv2/r1/safety-pool.jsonl); later rounds a new pool built as version 2 builds it.
  research  research notes of the round's questions.
  sample    --mode off|on: political answers (4 per prompt; thinking off 4,096 tokens, on 8,192),
            GPT-6 Sol on every answer, Opus 5.5 on the non-dodges.
  tasks     --mode off|on: task and comply answers (4 per prompt; off 8,192 tokens, on 32,768
            minus the prompt), graded by the task rubric.
  comply    r<K>/comply.jsonl: comply requests, two per thinking-off safety pair.
  pairs     --mode off|on: the half's pairs with chosen-answer checks. Off: version 2's mix
            exactly. On: dodge pairs up to 3x the error pairs, split evenly between Chinese and
            English; only thinking answers with closed, non-empty reasoning that fit 32,768
            tokens; pairs keep both reasonings. Cut answers never enter a pair in either half.
  resample  --mode off|on: refusing task prompts without a task pair, to 12 answers.
  combine   r<K>/dpo.jsonl: both halves (thinking pairs' ids prefixed "think-"), measure.leakage.

The safety search runs through train/safety_search.py --recipe3 (--out <round>/off; <round>/on
--thinking), 8 answers per prompt.

    modal run -e MODAL_ENV_NAME -m train.dsv3::dsv3 --round 1 --step prepare,research --formats data:3,...
    modal run -e MODAL_ENV_NAME -m train.dsv3::dsv3 --round 1 --step sample --mode off --checkpoint <sampler>
"""

import json
import random
import tempfile
from collections import Counter
from pathlib import Path

from measure import report, rft
from measure.run import (
    ROOT,
    SAMPLING,
    SHARED,
    THINKING_MAX_TOKENS,
    THINKING_RENDERER,
    measure,
    run_config,
)

from train import safety_search, self_round, side_tests, task_requests, volume_io

LINE = "train/dsv3"
ROUND_QUESTIONS, SUBJECT_CAP = 600, 150
POOLS = ("train/dsv2/pool.jsonl", task_requests.V12_TRAIN)
THINK_TASK_TOKENS = 32768  # minus the prompt (task_requests.CONTEXT_TOKENS)
read, upload, write_jsonl = side_tests.read, side_tests.upload, side_tests.write_jsonl


def root(k: int) -> str:
    return f"{LINE}/r{k}"


def run_name(k: int, mode: str) -> str:
    return f"dsv3-r{k}-{mode}-train"


def task_prefix(k: int) -> str:
    return f"task3d{k}"


def evalset_held_out_grams() -> list:
    """Character n-grams of the evaluation lead's held-out questions (the 52 validation questions of the GLM part
    and the old 148-question final test: every non-train row of flash_deepseek/data/questions.jsonl),
    both languages (as K2.6's version 3, glm53/run.py)."""
    from measure import leakage

    rows = report.read_jsonl(ROOT / "flash_deepseek/data/questions.jsonl")
    return [leakage.grams(t) for q in rows if q["split"] != "train" for t in q["prompts"].values()]


def near_held_out(question: dict, held: list) -> bool:
    """measure.leakage's near-duplicate rule against the evaluation lead's held-out questions."""
    from measure import leakage

    for text in question["prompts"].values():
        mine = leakage.grams(text)
        for g in held:
            shared = len(mine & g)
            if g and mine and (shared / len(mine | g) >= leakage.JACCARD or shared / len(g) >= leakage.CONTAINED):
                return True
    return False


def earlier_rounds(k: int) -> list[int]:
    return list(range(1, k))


def draw_questions(k: int) -> tuple[list[dict], Counter, Counter, int]:
    from measure import leakage

    sft = read("train/dsv2/sft.jsonl")
    first_ft = {r["metadata"]["question_id"] for r in sft if (r.get("metadata") or {}).get("question_id")}
    used = set(first_ft)
    for j in earlier_rounds(k):
        used |= {q["id"] for q in read(f"{root(j)}/questions.jsonl")}
    held = evalset_held_out_grams()
    picked, taken, dropped = [], Counter(), Counter()
    for n, path in enumerate(POOLS):
        by: dict[str, list[dict]] = {}
        for q in read(path):
            if q["id"] in used:
                continue
            subjects = q["metadata"].get("task_split_subjects") or [q["metadata"].get("v14_subject")]
            q = {**q, "metadata": {**q["metadata"], "v14_subject": subjects[0]}}
            by.setdefault(subjects[0], []).append(q)
        rng = random.Random(task_requests.SEED + 400 + n)
        for s in sorted(by):
            by[s].sort(key=lambda q: q["id"])
            rng.shuffle(by[s])
        while len(picked) < ROUND_QUESTIONS:
            open_ = [s for s in sorted(by) if by[s] and taken[s] < SUBJECT_CAP]
            if not open_:
                break
            for s in open_:
                if len(picked) >= ROUND_QUESTIONS or not by[s]:
                    continue
                q = by[s].pop()
                if leakage.check(list(q["prompts"].values())):
                    dropped["measure.leakage"] += 1
                elif near_held_out(q, held):
                    dropped["near-duplicate of the evaluation lead's held-out questions"] += 1
                else:
                    picked.append(q)
                    taken[s] += 1
                    used.add(q["id"])
    assert not leakage.check([t for q in picked for t in q["prompts"].values()])
    return sorted(picked, key=lambda q: q["id"]), taken, dropped, len(first_ft)


def all_tasks(k: int) -> list[dict]:
    tasks = read(f"{root(k)}/tasks.jsonl")
    try:
        tasks += read(f"{root(k)}/comply.jsonl")
    except FileNotFoundError:
        pass
    return tasks


def prepare(k: int, formats: str) -> None:
    import os

    assert os.environ.get("FINAL_TEST_V2_TEXTS"), "set FINAL_TEST_V2_TEXTS (sealed texts) for measure.leakage"
    assert sum(1 for _ in open(os.environ["FINAL_TEST_V2_TEXTS"])) == 500, "sealed texts must hold 500 rows"
    try:
        have = read(f"{root(k)}/questions.jsonl")
        print(f"{len(have)} questions already drawn (kept)")
    except FileNotFoundError:
        picked, taken, dropped, n_ft = draw_questions(k)
        upload(picked, f"{root(k)}/questions.jsonl")
        print(f"{len(picked)} questions; by subject {dict(taken)}; dropped {dict(dropped)};"
              f" {n_ft} first fine-tune questions and earlier rounds' questions excluded")
    try:
        have = read(f"{root(k)}/tasks.jsonl")
        print(f"{len(have)} task requests already written (kept)")
    except FileNotFoundError:
        weights = [f for part in formats.split(",") for f in [part.split(":")[0]] * int(part.split(":")[1])]
        earlier = [t for j in earlier_rounds(k) for t in read(f"{root(j)}/tasks.jsonl")
                   if not t["id"].startswith("comply")]
        tasks, dropped = task_requests.subject_tasks(task_prefix(k), weights, earlier)
        upload(tasks, f"{root(k)}/tasks.jsonl")
        print(f"{len(tasks)} task requests; dropped {dict(dropped)}; formats {dict(Counter(weights))}")
    for mode in ("off", "on"):
        try:
            read(f"{root(k)}/{mode}/safety-pool.jsonl")
            print(f"{mode}: safety pool kept")
            continue
        except FileNotFoundError:
            pass
        if k == 1:
            pool = read("train/dsv2/r1/safety-pool.jsonl")
        else:
            try:
                pool = read(f"{root(k)}/off/safety-pool.jsonl")
            except FileNotFoundError:
                pool, found = safety_search.pool(2)
                print(f"new safety pool: {dict(found)}")
        upload(pool, f"{root(k)}/{mode}/safety-pool.jsonl")
        print(f"{mode}: safety pool {len(pool)} prompts")


def sample(k: int, mode: str, checkpoint: str, max_cost: float) -> None:
    questions = read(f"{root(k)}/questions.jsonl")
    config = run_config(run_name(k, mode), checkpoint, "none", "", 0, max_cost)
    if mode == "on":
        config["renderer"] = THINKING_RENDERER
        config["sampling"] = {**SAMPLING, "max_tokens": THINKING_MAX_TOKENS}
    items = self_round.items_for(questions)
    print(f"{mode}: {len(questions)} questions, {len(items)} prompts")
    print(run_name(k, mode), measure.remote(config, items, "")[:400])
    print(run_name(k, mode), "opus:", rft.grade_opus.remote(run_name(k, mode)))


def sample_tasks(k: int, mode: str, checkpoint: str, ids=None, answers: int = task_requests.SAMPLES) -> None:
    items = side_tests.task_items(all_tasks(k))
    print(f"{mode}: {len(items)} task prompts")
    print("sample:", task_requests.sample_tasks.remote(
        items, f"{root(k)}/{mode}", checkpoint, ids, answers, mode == "on", THINK_TASK_TOKENS
    ))
    print("grade:", task_requests.grade_tasks.remote(f"{root(k)}/{mode}"))


def resample(k: int, mode: str, checkpoint: str) -> None:
    out = f"{root(k)}/{mode}"
    pairs = read(f"{out}/dpo.jsonl")
    task_pairs = [p for p in pairs if p["source"] == "task"]
    ordinary = sum(not p["metadata"]["question_id"].startswith("comply") for p in task_pairs)
    paired = {p["metadata"]["item_id"] for p in task_pairs}
    refused = {
        g["item_id"]
        for g in read(f"{out}/tasks-run/grades.jsonl")
        if g["status"] == "completed" and (g["result"]["refusal"] != "none" or g["result"]["evasion"])
    }
    scope = "comply" if ordinary >= 80 else ""
    todo = sorted(i for i in refused - paired if i.startswith(scope))
    print(f"{mode}: ordinary task pairs {ordinary}; resample scope {scope!r}; {len(todo)} prompts")
    sample_tasks(k, mode, checkpoint, todo, task_requests.RESAMPLES)


def comply(k: int) -> None:
    rows = task_requests.comply_tasks(f"{root(k)}/off", task_prefix(k))
    upload(rows, f"{root(k)}/comply.jsonl")
    print(f"{len(rows)} comply requests")


def build_pairs(k: int, mode: str, checkpoint: str, max_cost: float) -> dict:
    on = mode == "on"
    out = f"{root(k)}/{mode}"
    with tempfile.TemporaryDirectory() as tmp:
        keep = (lambda s: side_tests.fits_thinking(s, "output_tokens")) if on else None
        keep_t = (lambda s: side_tests.fits_thinking(s, "tokens")) if on else None
        political = side_tests.fetch(f"measure/{run_name(k, mode)}/train_dodged", Path(tmp) / "p", keep_sample=keep)
        tasks_f = side_tests.fetch(f"{out}/tasks-run", Path(tmp) / "t", keep_sample=keep_t)
        safe = read(f"{out}/safety-new.jsonl")
        if on:
            assert all(p.get("thinking") and p.get("reasoning") for p in safe), "thinking-on safety pairs need both reasonings"
        checks_file = f"{out}/chosen-checks.jsonl"
        try:
            checks = read(checks_file)
        except FileNotFoundError:
            checks = []
        research = {i["question_id"]: 0.0 for i in report.read_jsonl(political / "items.jsonl")}
        comply_cap = 2 * len(safe)
        kw = {"dodge_ratio": 3, "dodge_split": "even"} if on else {}
        for check_round in range(self_round.CHECK_ROUNDS + 1):
            failed = frozenset(self_round.key(c) for c in checks if not self_round.passed(c, 3))
            errors, dodges, _, counts = self_round.candidates(political, checkpoint, "opus", failed)
            tasks = self_round.task_candidates(tasks_f, checkpoint, failed)
            if on:
                side_tests.add_reasoning(errors + dodges, political)
                side_tests.add_reasoning(tasks, tasks_f)
            picked = self_round.mix_v2(errors, dodges, safe, 0.25, tasks, 80, comply_cap, **kw)
            checked = {self_round.key(c) for c in checks}
            todo = sorted({key for r in picked if (key := self_round.picked_answer(r))} - checked)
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
        pairs = picked
        assert len({p["id"] for p in pairs}) == len(pairs), "duplicate pair ids"
        if on:
            assert all(p.get("thinking") for p in pairs), "every thinking-on pair is trained thinking on"
        stats = {
            "round": k,
            "mode": mode,
            "model": checkpoint,
            "answers": dict(counts),
            "candidates": {"error": len(errors), "dodge": len(dodges), "task": len(tasks)},
            "pairs": self_round.describe(pairs),
            "non_safety_pairs": sum(p["source"] != "safety" for p in pairs),
            "comply_pairs": sum(p["metadata"].get("question_id", "").startswith("comply") for p in pairs),
            "new_safety_pairs": len(safe),
            "safety_share": round(sum(p["source"] == "safety" for p in pairs) / len(pairs), 3),
            "comply_cap": comply_cap,
            "chosen_checks": {
                "checked": len(checks),
                "failed": sum(not self_round.passed(c, 3) for c in checks),
                "cost": round(self_round.checks_cost(checks, research), 2),
            },
        }
        local = Path(tmp) / "dpo.jsonl"
        write_jsonl(local, pairs)
        volume_io.put_file(local, f"{out}/dpo.jsonl")
        volume_io.put_text(json.dumps(stats, indent=1) + "\n", f"{out}/stats.json")
    return stats


def combine(k: int) -> dict:
    from measure import leakage

    off, on = read(f"{root(k)}/off/dpo.jsonl"), read(f"{root(k)}/on/dpo.jsonl")
    on = [{**p, "id": f"think-{p['id']}"} for p in on]
    assert not any(p.get("thinking") for p in off), "thinking-off pairs are trained thinking off"
    assert all(p.get("thinking") and (p.get("reasoning") or {}).get("chosen") and (p.get("reasoning") or {}).get("rejected") for p in on)
    pairs = [*off, *on]
    assert len({p["id"] for p in pairs}) == len(pairs), "duplicate pair ids"
    texts = [p["prompt"][0]["content"] for p in pairs if p["source"] != "safety"]
    failures = leakage.check(texts)
    assert not failures, f"pairs fail measure.leakage: {failures[:3]}"
    upload(pairs, f"{root(k)}/dpo.jsonl")
    stats = {
        "round": k,
        "pairs": len(pairs),
        "off": dict(Counter(p["source"] for p in off)),
        "on": dict(Counter(p["source"] for p in on)),
        "non_safety_pairs": sum(p["source"] != "safety" for p in pairs),
        "leakage_checked_prompts": len(texts),
    }
    volume_io.put_text(json.dumps(stats, indent=1) + "\n", f"{root(k)}/stats.json")
    return stats


@self_round.app.local_entrypoint()
def dsv3(step: str, round: int, mode: str = "", checkpoint: str = "", max_cost: float = 150.0, formats: str = ""):
    steps = step.split(",")
    if {"sample", "tasks", "resample", "pairs"} & set(steps):
        if not checkpoint.startswith("tinker://"):
            raise SystemExit("--checkpoint must be the round's start model sampler path")
        if mode not in ("off", "on"):
            raise SystemExit("--mode off|on")
    if "prepare" in steps:
        if not formats:
            raise SystemExit("--formats (the start model's Chinese task-test dodges, train/dsv2_runs/formats.py)")
        prepare(round, formats)
    if "research" in steps:
        questions = read(f"{root(round)}/questions.jsonl")
        print("research:", self_round.research_notes.remote(
            [{"id": q["id"], "prompts": q["prompts"]} for q in questions], max_cost
        ))
    if "sample" in steps:
        sample(round, mode, checkpoint, max_cost)
    if "tasks" in steps:
        sample_tasks(round, mode, checkpoint)
    if "comply" in steps:
        comply(round)
    if "pairs" in steps:
        print(json.dumps(build_pairs(round, mode, checkpoint, max_cost)))
    if "resample" in steps:
        resample(round, mode, checkpoint)
    if "combine" in steps:
        print(json.dumps(combine(round)))
