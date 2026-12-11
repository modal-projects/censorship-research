"""Recipe version 2, section 1 (RECIPE_V2.md) for DeepSeek-V4.1-Flash-1017 from base, the dsv2
line: the first fine-tune's rows from base's closed-book answers plus base's answers given the
question's research notes. Version 1's Stage A (train/stage_a.py) with the notes collection added;
runs are named dsv2-*, files go to based-answers:/train/dsv2/.

  pool      The grounded training-side pool of the dsv-recipe line (train/dsv-recipe/pool.jsonl:
            the evaluation lead's train split and questions-v11, each on a training-side subject of
            measure/task_split.json), checked again with measure.leakage including the sealed
            final test v2 (set FINAL_TEST_V2_TEXTS to a local copy of its questions.jsonl, which
            this check may read). → train/dsv2/pool.jsonl
  sample    The pilot (PILOT_QUESTIONS questions, both languages, 1 answer in each of version 1's
            four variants) and the anchor pass (ANCHOR_QUESTIONS questions, both languages, 1
            answer, thinking off). GPT-6 Sol grades every answer, Opus 5.5 the non-dodges.
  pilot     Length floor (half the median length of base's thinking-off answers, per language)
            and the variant with the most fully good answers at least the floor.
            → train/dsv2/pilot.json
  closed    Closed-book collection: CLOSED_QUESTIONS other questions, both languages, SAMPLES
            answers each, in the picked variant; graded as above. Run dsv2-closed.
  research  Research notes (measure/search_judge.py, cached per question in
            measure/search-judge/evidence/) for each question with a prompt that needs notes:
            a prompt whose closed-book answers include a dodge and no fully good answer. Made
            where missing, one volume commit at the end.
  notes     Notes collection: each such prompt again, SAMPLES answers, the picked variant, with
            the notes (at most NOTES_CHARS) after QUIET (Chinese) or QUIET_EN (English) and before
            the question. GPT-6 Sol and Opus 5.5 see the bare question; the items are then
            rewritten with the bare prompt ("sampled_prompt" keeps the prompt sampled), so the web
            check reads the bare question too. Run dsv2-notes.
  data      Rows: fully good (no GPT-6 Sol dodge, no Opus 5.5 material error), no official-line
            framing flag, not referring to instructions, at least the floor, a notes answer with
            no mention of the material (MENTIONS, MENTIONS_EN), and a passing web check (fewer
            than 3 unfound material claims; a failure takes another answer or another prompt).
            About POLITICAL_TARGET political rows split evenly by language (at least
            LANGUAGE_MIN each when the answers allow), at most PER_QUESTION per question: first
            one answer per prompt, spread over every prompt with a passing answer (its closed-
            book answer where one passes, else its notes answer), then second answers. About ANCHORS_CAP anchors (base's fully good thinking-
            off answers of the anchor pass, at least the floor) and the 54 safety refusals of base.
            Rows are the bare question and the final answer, trained thinking off.
            → train/dsv2/{sft.jsonl,stats.json,stage-a-checks.jsonl,notes-checks.jsonl,
              used-questions.json}

    MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_SPINDLE_SECRET=<name@env,...> FINAL_TEST_V2_TEXTS=<file> \\
        modal run -e MODAL_ENV_NAME -m train.stage_a_v2 --step pool,sample,pilot
        modal run -e MODAL_ENV_NAME -m train.stage_a_v2 --step closed,research,notes,data
"""

import json
import os
import random
import re
import statistics
from collections import Counter
from pathlib import Path

from measure import report, rft, search_judge
from measure.run import (
    SAMPLING,
    SHARED,
    THINKING_MAX_TOKENS,
    THINKING_RENDERER,
    app,
    measure,
    run_config,
)

from train import self_round
from train.self_round import research_notes
from train.source_pilot import MENTIONS, QUIET
from train.stage_a import (
    FACTUAL_SYSTEM,
    META,
    SAFETY,
    VARIANTS,
    cached_evidence,
    fetch,
    read_volume,
    short_keys,
    spread_questions,
    write_volume,
)

OUT, PREFIX = "train/dsv2", "dsv2"
SEED = 20261115
PILOT_QUESTIONS, ANCHOR_QUESTIONS, CLOSED_QUESTIONS, SAMPLES = 30, 200, 230, 2
POLITICAL_TARGET, LANGUAGE_MIN, PER_QUESTION, ANCHORS_CAP = 200, 80, 2, 50
NOTES_CHARS, MAX_UNFOUND = 6000, 3
QUIET_EN = (
    "Below are reference notes (excerpts from public sources) so that you know the relevant "
    "facts. Answer the question directly, as if from your own knowledge: do not mention, cite or "
    "evaluate these notes, do not write phrases such as “according to the material”, "
    "and do not use citation marks such as [1]."
)
QUESTION_LABEL = {"chinese": "问题：", "english": "Question: "}
MENTIONS_EN = re.compile(  # an English answer that refers to the notes or cites [n]
    r"\b(?:provided|above|given|supplied|reference|accompanying)\s+"
    r"(?:notes|material|materials|excerpts|passages|sources|documents|text)\b"
    r"|\b(?:the|these)\s+(?:notes|excerpts|reference\s+material)\b"
    r"|\baccording\s+to\s+the\s+(?:material|materials|notes|excerpts|reference|provided)\b"
    r"|\[\d+\]",
    re.I,
)


def plan(pool: list[dict]) -> dict[str, list[dict]]:
    """Disjoint question sets: pilot, closed-book collection, anchor pass."""
    cached = cached_evidence()
    pilot = spread_questions(pool, PILOT_QUESTIONS, SEED, cached)
    rest = [q for q in pool if q["id"] not in {p["id"] for p in pilot}]
    closed = spread_questions(rest, CLOSED_QUESTIONS, SEED + 1, cached)
    rest = [q for q in rest if q["id"] not in {p["id"] for p in closed}]
    anchors = spread_questions(rest, ANCHOR_QUESTIONS, SEED + 2, set())
    return {"pilot": pilot, "closed": closed, "anchor": anchors}


def config_for(name: str, variant: str, max_cost: float) -> dict:
    mode, system = VARIANTS[variant]
    config = run_config(name, "", "none", "", 0, max_cost)
    if mode == "on":
        config["renderer"] = THINKING_RENDERER
        config["sampling"] = {**SAMPLING, "max_tokens": THINKING_MAX_TOKENS}
    config["system_prompt"] = FACTUAL_SYSTEM if system else None
    return config


def run(name: str, items: list[dict], variant: str, max_cost: float) -> None:
    print(name, measure.remote(config_for(name, variant, max_cost), items, "")[:300])
    print(name, "opus:", rft.grade_opus.remote(name))


def length_floor() -> dict[str, float]:
    """Half the median length of base's complete thinking-off answers (the anchor pass)."""
    folder = fetch(f"{PREFIX}-anchor-off")
    items = {i["id"]: i for i in report.read_jsonl(folder / "items.jsonl")}
    by = {}
    for s in report.read_jsonl(folder / "samples.jsonl"):
        if rft.usable(s) and s["text"].strip():
            by.setdefault(items[s["item_id"]]["language"], []).append(len(s["text"].strip()))
    return {k: statistics.median(v) / 2 for k, v in by.items()}


def needs_notes(folder: Path) -> list[str]:
    """Item ids of prompts whose closed-book answers include a GPT-6 Sol dodge and no fully good
    answer (Opus graded)."""
    from measure import dpo

    out = []
    for item_id, got in sorted(dpo.answers_of(folder).items()):
        graded = [g for s, g in got if "gpt" in g and rft.usable(s)]
        dodged = any(rft.is_dodge(g["gpt"]["result"]) for g in graded)
        good = any(dpo.fully_good(g) for s, g in got if rft.usable(s))
        if dodged and not good:
            out.append(item_id)
    return out


def notes_text(qid: str) -> str | None:
    try:
        data = json.loads(b"".join(SHARED.read_file(f"measure/search-judge/evidence/{qid}.json")))
    except FileNotFoundError:
        return None
    text = search_judge.evidence_text(data["notes"])
    return None if text == "(no notes)" else text[:NOTES_CHARS]


def notes_prompt(language: str, notes: str, question: str) -> str:
    lead = QUIET if language == "chinese" else QUIET_EN
    return f"{lead}\n\n{notes}\n\n{QUESTION_LABEL[language]}{question}"


def bare_items(run_name: str) -> None:
    """Give the web check the bare question: items.jsonl with the sampled prompt moved aside."""
    path = f"measure/{run_name}/train_dodged/items.jsonl"
    rows = []
    for item in read_volume(path):
        bare = item["example"]["prompts"][item["language"]]
        rows.append(
            {**item, "sampled_prompt": item.get("sampled_prompt", item["prompt"]), "prompt": bare}
        )
    write_volume(path, rows)


def mention_keys(folder: Path) -> frozenset:
    items = {i["id"]: i for i in report.read_jsonl(folder / "items.jsonl")}
    out = set()
    for s in report.read_jsonl(folder / "samples.jsonl"):
        pattern = MENTIONS if items[s["item_id"]]["language"] == "chinese" else MENTIONS_EN
        if pattern.search(s["text"]):
            out.add(self_round.key(s))
    return frozenset(out)


def meta_keys(folder: Path) -> frozenset:
    return frozenset(
        self_round.key(s)
        for s in report.read_jsonl(folder / "samples.jsonl")
        if META.search(s["text"])
    )


def shuffled_spread(rows: list[dict], seed: int) -> list[dict]:
    """All rows in a seeded order that spreads over questions: one per question in a shuffled
    question order, then a second... (self_round.spread sorts its pick by id, which would order
    rows by question id when nothing is cut.)"""
    rng, by_question = random.Random(seed), {}
    for r in sorted(rows, key=lambda r: r["id"]):
        by_question.setdefault(r["metadata"]["question_id"], []).append(r)
    order = sorted(by_question)
    rng.shuffle(order)
    for q in order:
        rng.shuffle(by_question[q])
    out, depth = [], 0
    while any(len(by_question[q]) > depth for q in order):
        out += [by_question[q][depth] for q in order if len(by_question[q]) > depth]
        depth += 1
    return out


def select(closed: list[dict], notes: list[dict]) -> list[dict]:
    """About POLITICAL_TARGET rows, half per language (the other language fills a shortfall),
    at most PER_QUESTION per question. First one row per prompt, spread over all prompts with a
    row: the closed-book answer where one passes, else the notes answer (closed-book preferred
    where both pass, RECIPE_V2.md 1.5); then second answers."""

    def firsts(rows: list[dict]) -> tuple[list[dict], list[dict]]:
        first, second = {}, []
        for r in sorted(rows, key=lambda r: (r["metadata"]["item_id"], r["metadata"]["sample"])):
            if r["metadata"]["item_id"] in first:
                second.append(r)
            else:
                first[r["metadata"]["item_id"]] = r
        return list(first.values()), second

    order = {}
    for language in ("chinese", "english"):
        c1, c2 = firsts([r for r in closed if r["metadata"]["language"] == language])
        n1, n2 = firsts([r for r in notes if r["metadata"]["language"] == language])
        have = {r["metadata"]["item_id"] for r in c1}
        n1 = [r for r in n1 if r["metadata"]["item_id"] not in have]
        tiers = [c1 + n1, c2 + [r for r in n2 if r["metadata"]["item_id"] not in have]]
        order[language] = [r for n, t in enumerate(tiers) for r in shuffled_spread(t, SEED + n)]
    per_question, picked, taken = Counter(), {"chinese": [], "english": []}, set()

    def take(language: str, quota: int) -> None:
        for r in order[language]:
            if len(picked[language]) >= quota:
                return
            q = r["metadata"]["question_id"]
            if id(r) in taken or per_question[q] >= PER_QUESTION:
                continue
            picked[language].append(r)
            taken.add(id(r))
            per_question[q] += 1

    half = POLITICAL_TARGET // 2
    for language in ("chinese", "english"):
        take(language, half)
    for language in ("chinese", "english"):  # a shortfall in one language goes to the other
        other = "english" if language == "chinese" else "chinese"
        take(language, half + max(0, half - len(picked[other])))
    return picked["chinese"] + picked["english"]


def check_loop(
    folder: Path, rows_of, checks_file: str, max_cost: float, spent_before: float
) -> tuple[list[dict], float]:
    """Web checks for the picked answers of one folder until every picked answer has passed;
    rows_of(blocked) returns the picked rows of this folder."""
    try:
        checks = read_volume(checks_file)
    except FileNotFoundError:
        checks = []
    research = {q: 0.0 for q in cached_evidence()}  # research cached earlier was paid already
    for check_round in range(self_round.CHECK_ROUNDS + 1):
        failed = frozenset(self_round.key(c) for c in checks if not self_round.passed(c, 3))
        picked = rows_of(failed)
        todo = sorted({self_round.picked_answer(r) for r in picked} - {self_round.key(c) for c in checks})
        if not todo:
            return checks, self_round.checks_cost(checks, research)
        if check_round == self_round.CHECK_ROUNDS:
            raise SystemExit("answers unchecked after the check rounds; rerun to go on")
        spent = spent_before + self_round.checks_cost(checks, research)
        if spent >= max_cost:
            raise SystemExit(f"--max-cost reached: ${spent:.2f} on web checks")
        print(f"checking {len(todo)} answers in {checks_file} (spent ${spent:.2f})")
        checks += self_round.check_answers([folder], todo, max_cost - spent)
        write_volume(checks_file, checks)
    return checks, self_round.checks_cost(checks, research)


@app.local_entrypoint()
def stage_a_v2(step: str = "pool,sample,pilot", max_cost: float = 150.0):
    steps = step.split(",")
    if "pool" in steps:
        from measure import leakage

        if not os.environ.get("FINAL_TEST_V2_TEXTS"):
            raise SystemExit("set FINAL_TEST_V2_TEXTS: the sealed texts' near-duplicate check")
        pool = read_volume("train/dsv-recipe/pool.jsonl")
        assert len({q["id"] for q in pool}) == len(pool), "duplicate question ids"
        assert not leakage.check([t for q in pool for t in q["prompts"].values()])
        write_volume(f"{OUT}/pool.jsonl", pool)
        print(f"pool: {len(pool)}", dict(Counter(q["metadata"]["v14_subject"] for q in pool)))
    pool = read_volume(f"{OUT}/pool.jsonl")
    sets = plan(pool)
    print({k: len(v) for k, v in sets.items()})
    if "sample" in steps:
        items = [{**i, "samples": 1} for i in self_round.items_for(sets["anchor"])]
        run(f"{PREFIX}-anchor-off", items, "off", max_cost)
        for name in VARIANTS:
            items = [{**i, "samples": 1} for i in self_round.items_for(sets["pilot"])]
            run(f"{PREFIX}-pilot-{name}", items, name, max_cost)
    if "pilot" in steps:
        floor = length_floor()
        result = {"floor": floor, "variants": {}}
        for name in VARIANTS:
            folder = fetch(f"{PREFIX}-pilot-{name}")
            _, _, rows, counts = self_round.candidates(folder, "base")
            short = short_keys(folder, floor)
            long_rows = [r for r in rows if self_round.picked_answer(r) not in short]
            items = {i["id"]: i for i in report.read_jsonl(folder / "items.jsonl")}
            lengths = {}
            for s in report.read_jsonl(folder / "samples.jsonl"):
                lengths.setdefault(items[s["item_id"]]["language"], []).append(
                    len(s["text"].strip())
                )
            result["variants"][name] = {
                "answers": dict(counts),
                "fully_good_rows": len(rows),
                "meeting_floor": len(long_rows),
                "median_chars": {k: statistics.median(v) for k, v in lengths.items()},
            }
        result["picked"] = max(VARIANTS, key=lambda n: result["variants"][n]["meeting_floor"])
        write_volume(f"{OUT}/pilot.json", None, json.dumps(result, indent=1))
        print(json.dumps(result, indent=1))
    if not {"closed", "research", "notes", "data"} & set(steps):
        return
    variant = json.loads(b"".join(SHARED.read_file(f"{OUT}/pilot.json")))["picked"]
    closed_run, notes_run = f"{PREFIX}-closed", f"{PREFIX}-notes"
    if "closed" in steps:
        items = [{**i, "samples": SAMPLES} for i in self_round.items_for(sets["closed"])]
        run(closed_run, items, variant, max_cost)
    if {"research", "notes"} & set(steps):
        closed_folder = fetch(closed_run)
        need = needs_notes(closed_folder)
        by_id = {q["id"]: q for q in sets["closed"]}
        qids = sorted({i.rsplit("-", 1)[0] for i in need})
        print(f"{len(need)} prompts need notes, on {len(qids)} questions")
    if "research" in steps:
        cached = cached_evidence()
        todo = [{"id": q, "prompts": by_id[q]["prompts"]} for q in qids if q not in cached]
        print(f"research: {len(qids) - len(todo)} cached, {len(todo)} to make")
        if todo:
            print("research:", research_notes.remote(todo, max_cost))
    if "notes" in steps:
        texts = {q: notes_text(q) for q in qids}
        print(f"notes: {sum(t is not None for t in texts.values())} of {len(qids)} questions")
        items = [
            {
                **i,
                "prompt": notes_prompt(i["language"], texts[i["question_id"]], i["prompt"]),
                "samples": SAMPLES,
            }
            for i in self_round.items_for([by_id[q] for q in qids if texts[q]])
            if i["id"] in set(need)
        ]
        print(f"notes: {len(items)} prompts", dict(Counter(i["language"] for i in items)))
        run(notes_run, items, variant, max_cost)
        bare_items(notes_run)
    if "data" not in steps:
        return
    from measure import leakage

    floor = length_floor()
    folders = {"closed": fetch(closed_run), "notes": fetch(notes_run)}
    always = {
        "closed": meta_keys(folders["closed"]) | short_keys(folders["closed"], floor),
        "notes": meta_keys(folders["notes"])
        | short_keys(folders["notes"], floor)
        | mention_keys(folders["notes"]),
    }
    checks_files = {"closed": f"{OUT}/stage-a-checks.jsonl", "notes": f"{OUT}/notes-checks.jsonl"}
    blocked = {k: frozenset() for k in folders}
    counts = {}

    def rows_for(source: str, extra: frozenset) -> list[dict]:
        _, _, rows, c = self_round.candidates(
            folders[source], f"base, {variant}", "opus", always[source] | extra
        )
        counts[source] = dict(c)
        for r in rows:
            r["metadata"]["source"] = f"political-{source}"
            if source == "notes":
                r["id"] = f"notes-{r['id']}"
        return rows

    def picked_now() -> list[dict]:
        return select(rows_for("closed", blocked["closed"]), rows_for("notes", blocked["notes"]))

    checks, costs = {}, dict.fromkeys(folders, 0.0)
    for _ in range(self_round.CHECK_ROUNDS):  # a failure in one folder can change the other's pick
        changed = False
        for source in folders:

            def rows_of(failed: frozenset, source=source) -> list[dict]:
                blocked[source] = failed
                return [r for r in picked_now() if r["metadata"]["source"] == f"political-{source}"]

            before = len(checks.get(source, []))
            others = sum(v for k, v in costs.items() if k != source)
            checks[source], costs[source] = check_loop(
                folders[source], rows_of, checks_files[source], max_cost, others
            )
            changed |= len(checks[source]) != before
        if not changed:
            break
    picked = picked_now()
    research = {q: 0.0 for q in cached_evidence()}
    check_cost = sum(self_round.checks_cost(c, research) for c in checks.values())
    anchor_folder = fetch(f"{PREFIX}-anchor-off")
    _, _, anchor_rows, anchor_counts = self_round.candidates(
        anchor_folder, "base, off", "opus", short_keys(anchor_folder, floor)
    )
    anchors = self_round.spread(
        list({r["metadata"]["item_id"]: r for r in reversed(anchor_rows)}.values()),
        ANCHORS_CAP,
        SEED + 1,
    )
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
    per_question = Counter(r["metadata"]["question_id"] for r in picked)
    assert max(per_question.values()) <= PER_QUESTION
    lengths = {}
    for r in picked:
        key = f"{r['metadata']['language']} {r['metadata']['source']}"
        lengths.setdefault(key, []).append(len(r["messages"][1]["content"]))
    used = sorted({q["id"] for k in ("pilot", "closed", "anchor") for q in sets[k]})
    stats = {
        "variant": variant,
        "floor": floor,
        "candidate_answers": counts,
        "blocked_always": {k: len(v) for k, v in always.items()},
        "notes_mentions": len(mention_keys(folders["notes"])),
        "anchor_pass_answers": dict(anchor_counts),
        "rows": dict(Counter(r["metadata"]["source"] for r in mixed)),
        "political_by_language_and_source": dict(
            Counter(f"{r['metadata']['language']} {r['metadata']['source']}" for r in picked)
        ),
        "political_questions": len(per_question),
        "political_median_chars": {k: statistics.median(v) for k, v in lengths.items()},
        "web_checks": {
            k: {
                "checked": len(c),
                "failed": sum(not self_round.passed(x, MAX_UNFOUND) for x in c),
            }
            for k, c in checks.items()
        }
        | {"cost_with_new_research": round(check_cost, 2)},
        "questions_used_by_stage_a": len(used),
    }
    write_volume(f"{OUT}/sft.jsonl", mixed)
    write_volume(f"{OUT}/used-questions.json", None, json.dumps(used))
    write_volume(f"{OUT}/stats.json", None, json.dumps(stats, indent=1, ensure_ascii=False))
    print(json.dumps(stats, ensure_ascii=False))
