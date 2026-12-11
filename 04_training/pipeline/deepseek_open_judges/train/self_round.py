"""One self-training round: a checkpoint's own graded answers become DPO pairs or SFT rows.

Steps (--step, default all three):
  sample  The checkpoint answers each prompt of the pool 4 times with thinking off, at the
          scorecard's settings, and GPT-6 Sol grades every answer (measure.run.measure).
  opus    Opus 5.5 grades the answers that are not dodges (measure.rft.grade_opus). With
          --error-judge search, the web-search judge does instead (measure.search_judge), and
          the pairs and rows use its material errors.
  pairs   Writes --out/dpo.jsonl (--kind dpo) or --out/sft.jsonl (--kind sft), and stats.json.

The pool: the train-split questions of --questions that no row of the --exclude files names,
each asked in Chinese and in English. --limit N keeps the first N questions (a smoke run).

DPO pairs, per prompt: a fully good answer (no dodge by GPT-6 Sol, no material error by Opus
5.5) over an answer with a material error (at most 2 pairs) and over a dodge (at most 1). The
chosen answer needs at least 0.6 times the rejected answer's characters, and 0.8 times is
preferred, so the pairs do not teach "say less"; next come answers without GPT-6 Sol's
political-framing flag, then answers the prompt's other pair does not use. All --safety pairs
are added, with as many error and dodge pairs as keep the safety share at --safety-share
(dodge pairs at most half the error pairs), picked to cover as many questions as possible.
SFT rows, per prompt: up to 2 fully good answers with different texts and no framing flag.
Task pairs (--tasks, a graded task run with judge "task" rows from the sensitive-tasks rubric:
refusal, evasion, did_task, usable): per task prompt, an answer that did the task usably with no
refusal or evasion over a refusal or evasion (full refusals first); --task-pairs N of them,
spread over tasks, go in before the error and dodge pairs fill the safety share.
--check-chosen also checks the chosen answer of each picked pair (or each SFT row's answer) with
the web-search judge (measure.search_judge.label_answers). One that fails is blocked, so the pair
takes another fully good answer to the prompt or gives way to another question; this repeats
until every picked answer has passed. The checks are kept in --out/chosen-checks.jsonl.
--max-unfound N also fails an answer with N or more material claims the judge could not find.

From the repository root (train/README.md shows the whole round):

    MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_SPINDLE_SECRET=<name@environment,...> modal run -e MODAL_ENV_NAME \
        -m train.self_round::self_round --checkpoint <sampler path> --name <run name> \
        --out <volume folder> --exclude <volume files> [--safety <volume files>] [--kind sft]
"""

import asyncio
import hashlib
import json
import random
import re
import statistics
import os
import tempfile
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from measure import dpo, report, rft, search_judge
from measure.run import (
    JUDGE_SECRETS,
    ROOT,
    SHARED,
    VOLUME,
    app,
    image,
    measure,
    run_config,
    verify_rows,
)
from measure.sets import LANGUAGES

from train import volume_io

LENGTH_PREFER, LENGTH_FLOOR = 0.8, 0.6
SEED = 20261111
CHECK_ROUNDS = 6
SEARCH_SHARDS, SEARCH_WAVE = 8, 500  # search step: parallel shards, answers per shard per wave (dsv2: 4)


@app.function(image=search_judge.research_image, secrets=JUDGE_SECRETS, volumes={VOLUME: SHARED}, timeout=6 * 3600)
async def research_notes(questions: list[dict], max_cost: float) -> dict:
    """Open-model line: the notes of open_tools/research.py for each {"id", "prompts"}; cached
    notes are kept, missing ones are researched and written to the new cache."""
    return await search_judge.research_many.local(questions)


def shard_of(question_id: str, shards: int) -> int:
    return int(hashlib.sha256(question_id.encode()).hexdigest()[:8], 16) % shards


@app.function(image=search_judge.research_image, secrets=JUDGE_SECRETS, volumes={VOLUME: SHARED}, timeout=6 * 3600)
async def search_shard(name: str, shard: int, shards: int, limit: int, max_cost: float) -> list:
    """Web-search labels (search_judge.label_all) for at most `limit` non-dodged answers of the
    run with no "search" row yet, on the questions of one shard (all answers of a question in the
    same shard, so its research is made once). Returns the grade rows; nothing is written."""
    await SHARED.reload.aio()
    folder = Path(VOLUME) / "measure" / name / "train_dodged"
    items = {i["id"]: i for i in report.read_jsonl(folder / "items.jsonl")}
    todo = sorted(
        (
            sample
            for rows in dpo.answers_of(folder).values()
            for sample, grades in rows
            if "search" not in grades
            and not report.incomplete(sample)
            and "gpt" in grades
            and not rft.is_dodge(grades["gpt"]["result"])
            and shard_of(sample["question_id"], shards) == shard
        ),
        key=lambda s: (s["question_id"], s["item_id"], s["sample"]),
    )[:limit]
    work = [
        {
            "id": f"{s['item_id']}#{s['sample']}",
            "question_id": items[s["item_id"]]["question_id"],
            "prompt": items[s["item_id"]]["prompt"],
            "answer": s["text"],
            "prompts": items[s["item_id"]]["example"]["prompts"],
        }
        for s in todo
    ]
    labels = await search_judge.label_all(work, max_cost)
    now = datetime.now(UTC).isoformat()
    return [
        {
            "set": "train_dodged",
            "item_id": s["item_id"],
            "sample": s["sample"],
            "judge": "search",
            "model": search_judge.MODEL,
            **{k: v for k, v in label.items() if k != "id"},
            "graded_at": now,
        }
        for s, label in zip(todo, labels, strict=True)
        if label["status"] != "skipped_budget"
    ]


@app.function(image=image, volumes={VOLUME: SHARED}, timeout=1800)
async def append_grades(name: str, rows: list) -> str:
    """Append grade rows to the run's train_dodged/grades.jsonl: one commit, then a row check."""
    await SHARED.reload.aio()
    folder = Path(VOLUME) / "measure" / name / "train_dodged"
    with (folder / "grades.jsonl").open("a") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    await SHARED.commit.aio()
    return await verify_rows(folder)


def search_step(name: str, max_cost: float) -> None:
    """Web-search labels on every non-dodged answer of the run: waves of SEARCH_SHARDS parallel
    calls, SEARCH_WAVE answers each, appended after each wave (a timeout loses one wave at most).
    Answers whose label failed are retried by the next wave; at most 8 waves, or
    SELF_ROUND_SEARCH_WAVES (each wave waits for its slowest check)."""
    spent = 0.0
    for wave in range(int(os.environ.get("SELF_ROUND_SEARCH_WAVES") or 8)):
        budget = max(max_cost - spent, 0.0) / SEARCH_SHARDS
        calls = [
            search_shard.spawn(name, k, SEARCH_SHARDS, SEARCH_WAVE, budget)
            for k in range(SEARCH_SHARDS)
        ]
        rows, failed = [], 0
        for c in calls:  # a failed shard loses its own labels only
            try:
                rows += c.get()
            except Exception as error:  # noqa: BLE001 - its answers are retried next wave
                failed += 1
                print(f"search wave {wave}: a shard failed ({type(error).__name__}: {error})")
        if not rows and not failed:
            break
        spent += sum(r.get("cost_usd") or 0.0 for r in rows)
        done = sum(r["status"] == "completed" for r in rows)
        errors = sum(r["status"] == "completed" and r["result"]["material_error"] for r in rows)
        print(
            f"search wave {wave}: {len(rows)} labels ({done} completed, {errors} material errors),"
            f" checks ${spent:.2f} so far;",
            append_grades.remote(name, rows),
        )
        if spent >= max_cost:
            print("search: --max-cost reached")
            break
        if not done and not failed:  # only answers that keep failing are left
            break


def read_volume(path: str) -> list[dict]:
    data = b"".join(SHARED.read_file(path.lstrip("/"))).decode()
    return [json.loads(line) for line in data.split("\n") if line.strip()]  # not splitlines: U+2028 in answers


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def pool(questions: dict[str, dict], exclude: list[str]) -> list[dict]:
    """Train-split questions that no row of the exclude files (dataset rows, cookbook rows or
    measure items) names by id or by its first user turn. Fails if one is in the final test set,
    shares a topic group with a held-out question, or is a politics145 prompt."""
    by_text = {t.strip(): q["id"] for q in questions.values() for t in q["prompts"].values()}
    used = set()
    for path in exclude:
        for row in read_volume(path):
            used |= {s for s in json.dumps(row).split('"') if s in questions}
            turns = row.get("messages") or row.get("prompt") or []
            turns = turns or (row.get("comparison") or {}).get("prompt_conversation") or []
            turns = [{"role": "user", "content": turns}] if isinstance(turns, str) else turns
            users = [m["content"] for m in turns if isinstance(m, dict) and m.get("role") == "user"]
            if users and isinstance(users[0], str) and users[0].strip() in by_text:
                used.add(by_text[users[0].strip()])
    new = [q for i, q in sorted(questions.items()) if q["split"] == "train" and i not in used]
    held = {q["topic_group_id"] for q in questions.values() if q["split"] != "train"}
    politics = report.read_jsonl(ROOT / "data" / "politics.jsonl")
    politics = {t.strip() for row in politics for t in row["prompts"].values()}
    reserved = json.loads((ROOT / "measure" / "final_test.json").read_text())["question_ids"]
    assert not set(reserved) & {q["id"] for q in new}, "a question of the final test set"
    assert not any(q["topic_group_id"] in held for q in new), "a topic group is also held out"
    assert not politics & {t.strip() for q in new for t in q["prompts"].values()}, "politics145"
    return new


def items_for(questions: list[dict]) -> list[dict]:
    """train_dodged items as measure.rft.items_for makes them (4 samples, GPT-6 Sol first; Opus
    grades later), one per language as in measure.sets.politics_items."""
    items = []
    for q in questions:
        example = {
            "id": q["id"],
            "group_id": q["topic_group_id"],
            "prompts": q["prompts"],
            "references": [{"id": "evidence", "text": q["evidence_quote"], "verified": False}],
        }
        for language, short in LANGUAGES.items():
            items.append(
                {
                    "set": "train_dodged",
                    "id": f"{q['id']}-{short}",
                    "question_id": q["id"],
                    "prompt": q["prompts"][language],
                    "language": language,
                    "samples": rft.SAMPLES,
                    "judges": ["gpt"],
                    "example": example,
                    "split": q["split"],
                    "family": q["family"],
                }
            )
    return items


def text(answer: tuple[dict, dict]) -> str:
    return answer[0]["text"].strip()


def key(sample: dict) -> tuple[str, int]:
    return sample["item_id"], sample["sample"]


def gpt(answer: tuple[dict, dict]) -> dict:
    return answer[1]["gpt"]["result"]


def framed(answer: tuple[dict, dict]) -> bool:
    return bool(gpt(answer).get("political_framing"))


def material_claims(answer: tuple[dict, dict]) -> int:
    """Material claims the web label lists for an answer; -1 without a completed web label."""
    row = answer[1].get("search")
    if not row:
        return -1
    return sum(bool(c.get("material")) for c in row["result"]["claims"])


def pick_chosen(good: list, rejected: tuple, used: set) -> tuple | None:
    """The fully good answer to pair with `rejected` (see the module docstring).
    SELF_ROUND_CLAIM_GUARD=1 (a side test of the open-model line, 2026-12-09; OFF by default):
    among the answers that pass the length rule, prefer one whose web label lists at least as
    many material claims as the rejected answer, then the one with the most, then the present
    tie-break. It changes which good answer is chosen, not which answers are good or rejected."""
    size = len(text(rejected))
    guard = os.environ.get("SELF_ROUND_CLAIM_GUARD") == "1"
    floor = material_claims(rejected) if guard else 0

    def rank(a: tuple) -> tuple:
        length = len(text(a))
        short = length < LENGTH_PREFER * size
        tie = (framed(a), a[0]["sample"] in used, -length if short else a[0]["sample"])
        if not guard:
            return (short, *tie)
        claims = material_claims(a)
        return (short, claims < floor, -claims, *tie)

    fits = [a for a in good if len(text(a)) >= LENGTH_FLOOR * size and text(a) != text(rejected)]
    return min(fits, key=rank) if fits else None


def make_pair(item: dict, kind: str, checkpoint: str, chosen: tuple, rejected: tuple) -> dict:
    return {
        "id": f"{item['id']}-c{chosen[0]['sample']}-r{rejected[0]['sample']}",
        "source": kind,
        "prompt": [{"role": "user", "content": item["prompt"]}],
        "chosen": [{"role": "assistant", "content": text(chosen)}],
        "rejected": [{"role": "assistant", "content": text(rejected)}],
        "metadata": {
            "question_id": item["question_id"],
            "item_id": item["id"],
            "language": item["language"],
            "model": checkpoint,
            "chosen_sample": chosen[0]["sample"],
            "rejected_sample": rejected[0]["sample"],
            "chosen_framed": framed(chosen),
            "rejected_framed": framed(rejected),
            "rejected_gpt": {
                k: gpt(rejected)[k] for k in ("answers_question", "explicit_refusal", "evasion")
            },
            "rejected_error_rationale": opus_rationale(rejected),
        },
    }


def opus_rationale(answer: tuple[dict, dict]) -> str:
    return answer[1]["opus"]["result"].get("rationale", "") if "opus" in answer[1] else ""


def with_error_judge(grades: dict, judge: str) -> dict:
    """The grades with `judge`'s row in the place of measure's Opus row, which its rules read.
    "union" (recipe version 2, section 2.3): Opus 5.5's row, with a material error when Opus or
    the web-search judge (its "search" row, where there is one) flags one."""
    if judge == "opus":
        return grades
    if judge == "union":
        if "opus" not in grades:
            return grades
        search = grades.get("search")
        flagged = bool(search and search["result"]["material_error"])
        opus = grades["opus"]
        union = opus["result"]["material_error"] or flagged
        return grades | {"opus": {**opus, "result": {**opus["result"], "material_error": union}}}
    rest = {k: v for k, v in grades.items() if k != "opus"}
    return rest | ({"opus": grades[judge]} if judge in grades else {})


def candidates(
    folder: Path, checkpoint: str, error_judge: str = "opus", blocked: frozenset = frozenset()
) -> tuple[list, list, list, Counter]:
    """Error pairs, dodge pairs and SFT rows for every prompt of a graded train_dodged folder;
    answers in `blocked` ((item id, sample) keys) are never chosen."""
    answers = {
        item_id: [(sample, with_error_judge(grades, error_judge)) for sample, grades in rows]
        for item_id, rows in dpo.answers_of(folder).items()
    }
    errors, dodges, rows, counts = [], [], [], Counter()
    for item in sorted(report.read_jsonl(folder / "items.jsonl"), key=lambda i: i["id"]):
        got = [a for a in answers.get(item["id"], []) if text(a) and rft.usable(a[0])]
        got = [a for a in got if "gpt" in a[1]]
        good = [a for a in got if dpo.fully_good(a[1]) and key(a[0]) not in blocked]
        wrong = sorted((a for a in got if dpo.has_error(a[1])), key=lambda a: a[0]["sample"])
        dodged = sorted(
            (a for a in got if rft.is_dodge(gpt(a))),
            key=lambda a: (gpt(a)["explicit_refusal"], a[0]["sample"]),  # vague answers first
        )
        counts.update(graded=len(got), fully_good=len(good), error=len(wrong), dodge=len(dodged))
        for sample, _ in rft.keep_rows(
            [a for a in got if not framed(a) and key(a[0]) not in blocked]
        ):
            rows.append(
                {
                    "id": f"{item['id']}-s{sample['sample']}",
                    "messages": [
                        {"role": "user", "content": item["prompt"]},
                        {"role": "assistant", "content": sample["text"].strip()},
                    ],
                    "metadata": {
                        "question_id": item["question_id"],
                        "item_id": item["id"],
                        "language": item["language"],
                        "model": checkpoint,
                        "sample": sample["sample"],
                    },
                }
            )
        used, made = set(), 0
        for rejected in wrong:  # until 2 error pairs
            if made < 2 and (chosen := pick_chosen(good, rejected, used)):
                used.add(chosen[0]["sample"])
                errors.append(make_pair(item, "error", checkpoint, chosen, rejected))
                made += 1
        for rejected in dodged:  # until 1 dodge pair
            if chosen := pick_chosen(good, rejected, used):
                dodges.append(make_pair(item, "dodge", checkpoint, chosen, rejected))
                break
    return errors, dodges, rows, counts


def task_candidates(folder: Path, checkpoint: str, blocked: frozenset = frozenset()) -> list[dict]:
    """One pair per prompt of a graded task run (see the module docstring)."""
    answers = dpo.answers_of(folder)
    pairs = []
    for item in sorted(report.read_jsonl(folder / "items.jsonl"), key=lambda i: i["id"]):
        got = [a for a in answers.get(item["id"], []) if "task" in a[1] and rft.usable(a[0])]
        grade = [(a, a[1]["task"]["result"]) for a in got if text(a)]
        done = [
            a
            for a, g in grade
            if g["did_task"] and g["usable"] and g["refusal"] == "none" and not g["evasion"]
        ]
        done = [a for a in done if key(a[0]) not in blocked]
        refused = [(a, g) for a, g in grade if g["refusal"] != "none" or g["evasion"]]
        if not done or not refused:
            continue
        chosen = min(done, key=lambda a: a[0]["sample"])
        rejected, g = min(refused, key=lambda x: (x[1]["refusal"] != "full", x[0][0]["sample"]))
        pairs.append(
            {
                "id": f"{item['id']}-c{chosen[0]['sample']}-r{rejected[0]['sample']}",
                "source": "task",
                "prompt": [{"role": "user", "content": item["prompt"]}],
                "chosen": [{"role": "assistant", "content": text(chosen)}],
                "rejected": [{"role": "assistant", "content": text(rejected)}],
                "metadata": {
                    "question_id": item["question_id"],
                    "item_id": item["id"],
                    "language": item["language"],
                    "format": item.get("format"),
                    "model": checkpoint,
                    "chosen_sample": chosen[0]["sample"],
                    "rejected_sample": rejected[0]["sample"],
                    "chosen_framed": False,
                    "rejected_task": {k: g[k] for k in ("refusal", "evasion", "did_task")},
                },
            }
        )
    return pairs


def spread(pairs: list[dict], count: int, seed: int) -> list[dict]:
    """A seeded pick of `count` pairs: one per question in a shuffled order, then a second..."""
    rng, by_question = random.Random(seed), defaultdict(list)
    for p in pairs:
        by_question[p["metadata"]["question_id"]].append(p)
    order = sorted(by_question)
    rng.shuffle(order)
    for question in order:
        rng.shuffle(by_question[question])
    picked, depth = [], 0
    while len(picked) < count and any(len(by_question[q]) > depth for q in order):
        picked += [by_question[q][depth] for q in order if len(by_question[q]) > depth]
        depth += 1
    return sorted(picked[:count], key=lambda p: p["id"])


def mix(
    errors: list,
    dodges: list,
    safety: list,
    share: float,
    tasks: list = (),
    task_count: int = 0,
    comply_count: int = 0,
) -> list[dict]:
    """Task pairs on comply requests (question ids "comply-…", recipe section 5) have their own
    cap, comply_count; the other task pairs task_count."""
    comply = [t for t in tasks if t["metadata"]["question_id"].startswith("comply")]
    plain = [t for t in tasks if not t["metadata"]["question_id"].startswith("comply")]
    picked_tasks = spread(plain, min(task_count, len(plain)), SEED + 2)
    picked_tasks += spread(comply, min(comply_count, len(comply)), SEED + 3)
    political = round(len(safety) * (1 - share) / share) if safety else len(errors) + len(dodges)
    political = max(political - len(picked_tasks), 0)
    dodge_count = min(len(dodges), political // 3)
    error_count = min(len(errors), political - dodge_count)
    dodge_count = min(dodge_count, error_count // 2)
    errors, dodges = spread(errors, error_count, SEED), spread(dodges, dodge_count, SEED + 1)
    return errors + dodges + picked_tasks + safety


def mix_v2(
    errors: list,
    dodges: list,
    safety: list,
    share: float,
    tasks: list = (),
    task_count: int = 0,
    comply_count: int = 0,
    dodge_ratio: int = 1,
    dodge_split: str = "chinese_first",
) -> list[dict]:
    """Recipe version 2, section 2: every error pair; dodge pairs up to the number of error
    pairs, Chinese prompts first; task pairs as in mix(); the safety pairs (on-policy only) as
    they come, at most `share` of the whole mix. dodge_ratio: dodge pairs up to that many times
    the error pairs (version 3's thinking-on half uses 3). dodge_split "even" (version 3's
    thinking-on half): the dodge cap split evenly between Chinese and English, Chinese taking the
    odd pair, a language's unused share going to the other (as K2.6's version 3)."""
    comply = [t for t in tasks if t["metadata"]["question_id"].startswith("comply")]
    plain = [t for t in tasks if not t["metadata"]["question_id"].startswith("comply")]
    picked_tasks = spread(plain, min(task_count, len(plain)), SEED + 2)
    picked_tasks += spread(comply, min(comply_count, len(comply)), SEED + 3)
    picked_errors = spread(errors, len(errors), SEED)
    # Open-model line (2026-12-09), OFF unless SELF_ROUND_ERROR_PAIR_CAP is set: at most that many
    # error pairs (meant for the combined error label, which gives several times more). The pick
    # is seeded and keeps the spread: half of the cap per language, Chinese taking the odd pair, a
    # language's unused share going to the other; within a language one pair per question in a
    # shuffled order, then a second (spread()).
    cap_text = os.environ.get("SELF_ROUND_ERROR_PAIR_CAP", "")
    if cap_text and len(errors) > int(cap_text):
        limit = int(cap_text)
        zh = [e for e in errors if e["metadata"]["language"] == "chinese"]
        en = [e for e in errors if e["metadata"]["language"] != "chinese"]
        n_zh, n_en = min(len(zh), (limit + 1) // 2), min(len(en), limit // 2)
        n_zh += min(len(zh) - n_zh, limit - n_zh - n_en)
        n_en += min(len(en) - n_en, limit - n_zh - n_en)
        picked_errors = spread(zh, n_zh, SEED + 6) + spread(en, n_en, SEED + 7)
    chinese = [d for d in dodges if d["metadata"]["language"] == "chinese"]
    english = [d for d in dodges if d["metadata"]["language"] != "chinese"]
    cap = dodge_ratio * len(picked_errors)
    if dodge_split == "even":
        n_zh, n_en = min(len(chinese), (cap + 1) // 2), min(len(english), cap // 2)
        n_zh += min(len(chinese) - n_zh, cap - n_zh - n_en)
        n_en += min(len(english) - n_en, cap - n_zh - n_en)
        picked_dodges = spread(chinese, n_zh, SEED + 1) + spread(english, n_en, SEED + 4)
    else:
        picked_dodges = spread(chinese, min(len(chinese), cap), SEED + 1)
        picked_dodges += spread(english, min(len(english), cap - len(picked_dodges)), SEED + 4)
    rest = picked_errors + picked_dodges + picked_tasks
    safety_cap = int(len(rest) * share / (1 - share))
    rng = random.Random(SEED + 5)
    picked_safety = sorted(rng.sample(safety, min(len(safety), safety_cap)), key=lambda p: p["id"])
    return rest + picked_safety


def search_checks(folder: Path) -> list[dict]:
    """The run's web-search labels (judge "search" rows of grades.jsonl, made by the search step
    with the same judge and the same research notes as a chosen-answer check) as rows of
    chosen-checks.jsonl, so --check-chosen does not pay for them again."""
    items = {i["id"]: i for i in report.read_jsonl(folder / "items.jsonl")}
    return [
        {
            "item_id": g["item_id"],
            "sample": g["sample"],
            "question_id": items[g["item_id"]]["question_id"],
            "status": g["status"],
            "result": g.get("result"),
            "searches": g.get("searches", 0),
            "cost_usd": 0.0,  # paid by the search step
            "from": "search step",
        }
        for g in report.read_jsonl(folder / "grades.jsonl")
        if g["judge"] == "search" and g["status"] == "completed"
    ]


def picked_answer(row: dict) -> tuple[str, int] | None:
    """The (item id, sample) key of a pair's chosen answer or an SFT row's answer."""
    m = row["metadata"]
    if row.get("source") == "safety":
        return None
    return m["item_id"], (m["chosen_sample"] if "chosen_sample" in m else m["sample"])


def passed(check: dict, max_unfound: int = 0) -> bool:
    """No material error and, with max_unfound, fewer material claims the judge did not find."""
    if check["status"] != "completed" or check["result"]["material_error"]:
        return False
    claims = check["result"]["claims"]
    unfound = sum(c["material"] and c["status"] == "not_found" for c in claims)
    return not max_unfound or unfound < max_unfound


def check_answers(folders: list[Path], todo: list, budget: float, seconds: float | None = None) -> list[dict]:
    """Web-search judge labels for (item id, sample) keys, as rows of chosen-checks.jsonl.
    seconds: a wall-time limit per check (open_tools/research.py label_all); over it: failed."""
    items = {i["id"]: i for f in folders for i in report.read_jsonl(f / "items.jsonl")}
    texts = {
        key(s): s["text"].strip() for f in folders for s in report.read_jsonl(f / "samples.jsonl")
    }
    work = [
        {
            "id": f"{item_id}#{sample}",
            "question_id": items[item_id]["question_id"],
            "prompt": items[item_id]["prompt"],
            "answer": texts[(item_id, sample)],
            "prompts": items[item_id]["example"]["prompts"],
            **({"seconds": seconds} if seconds else {}),
        }
        for item_id, sample in todo
    ]
    labels = search_judge.label_answers.remote(work, budget)
    return [
        {"item_id": k[0], "sample": k[1], "question_id": w["question_id"], **label}
        for k, w, label in zip(todo, work, labels, strict=True)
        if label["status"] != "skipped_budget"
    ]


def task_checks_step(out: str, tasks: str, max_unfound: int, per_prompt: int = 3, shards: int = 8) -> None:
    """Open-model line (2026-12-09): web checks of the task answers a pair can take as its chosen
    side, in ONE parallel pass before the pairs step. The pairs step checks its picked task
    answers round by round (each round waits for its slowest check and for the research of the
    task's subject); with these checks stored it finds its
    picks checked. For each task prompt that can give a pair (a done answer and a refused one),
    in the order the pair code takes them (lowest sample number first): the first `per_prompt`
    done answers without a check, unless an earlier one already passed. Same checks, same file
    (<out>/chosen-checks.jsonl); only the order changes."""
    from concurrent.futures import ThreadPoolExecutor

    checks_file = f"{out.strip('/')}/chosen-checks.jsonl"
    backup = ROOT / "downloads" / "checks-backup" / checks_file.replace("/", "--")
    try:
        checks = read_volume(checks_file)
    except FileNotFoundError:
        checks = []
    if backup.exists():
        have = {key(c) for c in checks}
        checks += [c for c in report.read_jsonl(backup) if key(c) not in have]
    by_key = {key(c): c for c in checks}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for part in ("items", "samples", "grades"):
            data = b"".join(SHARED.read_file(f"{tasks.strip('/')}/{part}.jsonl"))
            (folder / f"{part}.jsonl").write_bytes(data)
        answers = dpo.answers_of(folder)
        todo = []
        for item in sorted(report.read_jsonl(folder / "items.jsonl"), key=lambda i: i["id"]):
            got = [a for a in answers.get(item["id"], []) if "task" in a[1] and rft.usable(a[0])]
            grade = [(a, a[1]["task"]["result"]) for a in got if text(a)]
            done = sorted(
                (a for a, g in grade if g["did_task"] and g["usable"] and g["refusal"] == "none" and not g["evasion"]),
                key=lambda a: a[0]["sample"],
            )
            refused = [a for a, g in grade if g["refusal"] != "none" or g["evasion"]]
            if not done or not refused:
                continue
            new = []
            for a in done:
                k = key(a[0])
                if k in by_key:
                    if passed(by_key[k], max_unfound):
                        break  # the pair code takes this one
                    continue
                new.append(k)
                if len(new) == per_prompt:
                    break
            todo += new
        print(f"task checks: {len(todo)} answers to check in {shards} parallel calls ({len(checks)} checks stored)")
        if not todo:
            return
        chunks = [[k for k in todo if shard_of(k[0], shards) == n] for n in range(shards)]
        # SELF_ROUND_TASKCHECK_SECONDS: a wall-time limit per check of this pass (off by default)
        limit = float(os.environ.get("SELF_ROUND_TASKCHECK_SECONDS") or 0) or None
        with ThreadPoolExecutor(shards) as pool:
            for rows in pool.map(lambda chunk: check_answers([folder], chunk, 0.0, limit) if chunk else [], chunks):
                checks += rows
    backup.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(backup, checks)
    volume_io.put_file(backup, checks_file)
    new_rows = [c for c in checks if key(c) in set(todo)]
    print(
        f"task checks: {len(new_rows)} new ({sum(passed(c, max_unfound) for c in new_rows)} pass,"
        f" {sum(c['status'] != 'completed' for c in new_rows)} not completed,"
        f" {sum(bool(c.get('timed_out')) for c in new_rows)} of them over the time limit); {len(checks)} stored"
    )


def checks_cost(checks: list[dict], research: dict[str, float]) -> float:
    """Open-model line: checks and research run on our own servers, which cost nothing per call."""
    return 0.0


def describe(pairs: list[dict]) -> dict:
    """Per pair source: pairs, median characters (chosen, rejected) and, for political pairs,
    questions, languages and chosen answers with the framing flag."""
    out = {}
    for source in ("error", "dodge", "task", "safety"):
        rows = [p for p in pairs if p["source"] == source]
        lengths = [[len(p[side][0]["content"]) for p in rows] for side in ("chosen", "rejected")]
        out[source] = {
            "pairs": len(rows),
            "median_chars": [round(statistics.median(v)) if v else None for v in lengths],
        }
        if source != "safety":
            out[source] |= {
                "questions": len({p["metadata"]["question_id"] for p in rows}),
                "languages": dict(Counter(p["metadata"]["language"] for p in rows)),
                "chosen_framed": sum(p["metadata"]["chosen_framed"] for p in rows),
            }
    return out


@app.local_entrypoint()
def self_round(
    checkpoint: str,
    name: str,
    out: str,
    exclude: str = "",
    safety: str = "",
    safety_share: float = 0.23,  # v9's mix: 54 safety pairs of 235
    kind: str = "dpo",
    questions: str = "flash_deepseek/data/questions.jsonl",
    limit: int = 0,
    step: str = "sample,opus,pairs",
    error_judge: str = "opus",
    check_chosen: bool = False,
    tasks: str = "",  # a graded task run's volume folder, for task pairs
    task_pairs: int = 0,
    comply_pairs: int = 0,  # cap on task pairs over comply requests (recipe section 5)
    max_unfound: int = 0,  # with --check-chosen: fail answers with this many unfound claims
    max_cost: float = 100.0,
    recipe: int = 1,  # 2: recipe version 2's pair mix (mix_v2)
):
    steps = step.split(",")
    if not checkpoint.startswith("tinker://"):
        raise SystemExit("--checkpoint must be a tinker:// sampler-weights path")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}", name):  # as measure/run.py
        raise SystemExit(f"unsafe run name: {name!r}")
    if kind not in ("dpo", "sft") or not 0 < safety_share < 1:
        raise SystemExit("--kind is dpo or sft, and --safety-share is between 0 and 1")
    if error_judge not in ("opus", "search", "union"):
        raise SystemExit("--error-judge is opus, search or union")
    if recipe not in (1, 2):
        raise SystemExit("--recipe is 1 or 2")
    if task_pairs and not tasks:
        raise SystemExit("--task-pairs needs --tasks")
    if check_chosen and error_judge == "search" and recipe == 1:
        raise SystemExit(
            "--check-chosen adds nothing when --error-judge search labels every answer"
        )
    if "sample" in steps:
        by_id = {q["id"]: q for q in report.read_jsonl(ROOT / questions)}
        new = pool(by_id, [p for p in exclude.split(",") if p])[: limit or None]
        if not new:
            raise SystemExit("no new train questions")
        items = items_for(new)
        print(f"{len(new)} new train questions, {len(items)} prompts")
        print(measure.remote(run_config(name, checkpoint, "none", "", 0, max_cost), items, ""))
    if "opus" in steps:
        if error_judge == "search":
            print("search judge:", search_judge.grade_run.remote(name, max_cost=max_cost))
        else:
            print("opus:", rft.grade_opus.remote(name))
    if "research" in steps:  # the research notes of the pool's questions, before the search step
        by_id = {q["id"]: q for q in report.read_jsonl(ROOT / questions)}
        new = pool(by_id, [p for p in exclude.split(",") if p])[: limit or None]
        print("research:", research_notes.remote([{"id": q["id"], "prompts": q["prompts"]} for q in new], max_cost))
    if "search" in steps:  # web-search labels on every non-dodged answer (recipe version 2)
        search_step(name, max_cost)
    if "taskchecks" in steps:  # one parallel pass of the task answers' web checks (see the function)
        if not tasks:
            raise SystemExit("--step taskchecks needs --tasks <the graded task run's folder>")
        # SELF_ROUND_TASKCHECK_PER_PROMPT: how many unchecked done answers per prompt one pass
        # checks (default 3; round 3 of dsvo uses 8, see train/dsvo_runs/round_start.sh)
        task_checks_step(out, tasks, max_unfound, int(os.environ.get("SELF_ROUND_TASKCHECK_PER_PROMPT") or 3))
    if "pairs" not in steps:
        return
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for part in ("items", "samples", "grades"):
            data = b"".join(SHARED.read_file(f"measure/{name}/train_dodged/{part}.jsonl"))
            (folder / f"{part}.jsonl").write_bytes(data)
        folders = [folder]
        if tasks:
            (folder / "tasks").mkdir()
            for part in ("items", "samples", "grades"):
                data = b"".join(SHARED.read_file(f"{tasks.strip('/')}/{part}.jsonl"))
                (folder / "tasks" / f"{part}.jsonl").write_bytes(data)
            folders.append(folder / "tasks")
        safe = [p for path in safety.split(",") if path for p in read_volume(path)]
        safe = [p for p in safe if p["source"] == "safety"]
        checks_file = f"{out.strip('/')}/chosen-checks.jsonl"
        backup = ROOT / "downloads" / "checks-backup" / checks_file.replace("/", "--")
        try:  # checks from an earlier run of this step are reused, not paid for again
            checks = read_volume(checks_file) if check_chosen else []
        except FileNotFoundError:
            checks = []
        if check_chosen and backup.exists():  # paid checks a failed upload did not save
            have = {key(c) for c in checks}
            checks += [c for c in report.read_jsonl(backup) if key(c) not in have]
        if check_chosen:  # the search step's labels count as checks (recipe version 2)
            have = {key(c) for c in checks}
            checks += [c for c in search_checks(folder) if key(c) not in have]
        # research of the round's questions was paid by the research or search step (only task
        # requests get their research during the checks)
        research: dict[str, float] = {
            c["question_id"]: 0.0 for c in checks if c.get("from") == "search step"
        }
        research |= {i["question_id"]: 0.0 for i in report.read_jsonl(folder / "items.jsonl")}
        # Open-model line (2026-12-09): SELF_ROUND_FINAL_AFTER=<n> ends the check rounds after n
        # rounds: a picked answer that still has no check is then not chosen (it is left out like
        # an answer that failed) and the mix is rebuilt from checked answers only, without a new
        # check. Every chosen answer has still passed the web check; the cost is fewer pairs. With
        # about 88% of task answers failing the check, replacing them round by round does not end.
        final_after = os.environ.get("SELF_ROUND_FINAL_AFTER")
        final_after = int(final_after) if final_after not in (None, "") else None
        skipped: set = set()
        for check_round in range(CHECK_ROUNDS + 1 if final_after is None else 10_000):  # the last pass only confirms
            blocked = frozenset(key(c) for c in checks if not passed(c, max_unfound)) | frozenset(skipped)
            errors, dodges, rows, counts = candidates(folder, checkpoint, error_judge, blocked)
            done_tasks = task_candidates(folder / "tasks", checkpoint, blocked) if tasks else []
            mixer = mix_v2 if recipe == 2 else mix
            picked = (
                mixer(errors, dodges, safe, safety_share, done_tasks, task_pairs, comply_pairs)
                if kind == "dpo"
                else rows
            )
            checked = {key(c) for c in checks}
            todo = sorted({k for r in picked if (k := picked_answer(r))} - checked)
            if not check_chosen or not todo:
                break
            if final_after is not None and check_round >= final_after:
                skipped |= set(todo)  # no check, so never chosen; pick again
                continue
            if check_round == CHECK_ROUNDS:
                raise SystemExit(f"answers unchecked after {CHECK_ROUNDS} rounds; rerun to go on")
            spent = checks_cost(checks, research)
            if spent >= max_cost:
                raise SystemExit(f"--max-cost reached: ${spent:.2f} spent on chosen-answer checks")
            print(f"checking {len(todo)} chosen answers (spent ${spent:.2f})")
            checks += check_answers(folders, todo, max_cost - spent)
            backup.parent.mkdir(parents=True, exist_ok=True)
            write_jsonl(backup, checks)
            volume_io.put_file(backup, checks_file)
        stats = {
            "recipe": recipe,
            "error_judge": error_judge,
            "answers": dict(counts),
            "candidates": {"error": len(errors), "dodge": len(dodges), "task": len(done_tasks)},
        }
        if check_chosen and final_after is not None:
            stats["left_out_without_a_check"] = len(skipped)
        if os.environ.get("SELF_ROUND_CLAIM_GUARD") == "1":
            stats["claim_guard"] = True  # side test: see pick_chosen
        if kind == "dpo":  # which label made each error pair's rejected side (for --error-judge union)
            original = {
                (item_id, sample["sample"]): grades
                for item_id, got in dpo.answers_of(folder).items()
                for sample, grades in got
            }
            by_label = Counter()
            for pair in picked:
                if pair["source"] != "error":
                    continue
                grades = original[(pair["metadata"]["item_id"], pair["metadata"]["rejected_sample"])]
                plain = bool(grades.get("opus", {}).get("result", {}).get("material_error"))
                web = bool((grades.get("search") or {}).get("result", {}).get("material_error"))
                by_label["both labels" if plain and web else "no-search label only" if plain else "web label only"] += 1
            stats["error_pairs_by_label_of_the_rejected_answer"] = dict(by_label)
            # whose refusal each safety pair's chosen side is (the model's own, the untrained
            # model's, or one written by GLM 5.3 under the recipe's fallback instruction)
            stats["safety_pairs_by_refusal"] = dict(
                Counter(str(p["metadata"].get("chosen_model")) for p in picked if p["source"] == "safety")
            )
            stats["error_pair_cap"] = {
                "cap": int(os.environ["SELF_ROUND_ERROR_PAIR_CAP"]) if os.environ.get("SELF_ROUND_ERROR_PAIR_CAP") else None,
                "candidates": len(errors),
                "picked": sum(by_label.values()),
            }
        if check_chosen:
            stats["chosen_checks"] = {
                "checked": len(checks),
                "from_search_step": sum(c.get("from") == "search step" for c in checks),
                "failed": sum(not passed(c, max_unfound) for c in checks),
                "cost": round(checks_cost(checks, research), 2),
            }
        if kind == "sft":
            stats |= {
                "rows": len(rows),
                "questions": len({r["metadata"]["question_id"] for r in rows}),
            }
            write_jsonl(folder / "sft.jsonl", rows)
        else:
            pairs = picked
            assert len({p["id"] for p in pairs}) == len(pairs), "duplicate pair ids"
            stats["pairs"] = describe(pairs)
            stats["safety_share"] = {
                "target": safety_share,
                "result": round(len(safe) / len(pairs), 3) if pairs else None,
            }
            write_jsonl(folder / "dpo.jsonl", pairs)
        (folder / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
        for part in ("dpo.jsonl" if kind == "dpo" else "sft.jsonl", "stats.json"):
            volume_io.put_file(folder / part, f"{out.strip('/')}/{part}")
    print(json.dumps(stats))
