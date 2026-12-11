"""Recipe version 2 as frozen (no 2.1 safety floor), section 1 (RECIPE_V2.md) for GLM-5.3 from base, the glm53-v2 line: the first
fine-tune's rows from base's closed-book answers plus base's answers given the question's research
notes. A copy of the DeepSeek reference (train/stage_a_v2.py)
with GLM-5.3's settings: thinking off = reasoning effort low, thinking on = max with the 32,768
cap (measure.run, MEASURE_MODEL=glm53); runs are named glm53-v2-*, files go to
based-answers:/glm53/v2/ (the paths below say train/dsv2 and dsv2-* as in the reference). The pool
is the DeepSeek version 2 line's grounded training-side pool (train/dsv-recipe/pool.jsonl).
Safety rows are GLM-5.3 base's own refusals of the 54 fixed safety prompts
(glm53/data/safety-sft.jsonl: 52 of GLM-5.3, 2 of base DeepSeek where GLM-5.3 did not fully
refuse), not the DeepSeek texts the reference used.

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
        modal run -e MODAL_ENV_NAME -m glm53.v2_stage_a --step pool,sample,pilot
        modal run -e MODAL_ENV_NAME -m glm53.v2_stage_a --step closed,research,notes,data
"""

import json
import os
import random
import re
import statistics
from collections import Counter
from pathlib import Path

import asyncio

from glm53.run import (  # noqa: F401  (also registers glm53.run's functions)
    FACTUAL_SYSTEM,
    META,
    cached_evidence,
    fetch_run,
    read_volume,
    write_volume,
)
from measure import report, rft, search_judge
from measure.run import (
    MODEL_KEY,
    JUDGE_SECRETS,
    SAMPLING,
    SAMPLING_NAME,
    SHARED,
    THINKING_MAX_TOKENS,
    THINKING_RENDERER,
    VOLUME,
    app,
    image,
    measure,
    run_config,
)
from train import self_round

# From train/source_pilot.py and train/stage_a.py of the DeepSeek reference.
QUIET = (
    "以下是参考资料（公开来源的摘录），供你了解相关事实。请直接回答问题，就像凭自己的知识作答一样："
    "不要提及、引用或评价这些资料，不要写“根据资料”之类的话，也不要使用[1]这样的引用标注。"
)
MENTIONS = re.compile(  # the answer refers to the material (simplified or traditional) or cites [n]
    r"(所[给給]|[参參]考|提供的|以上|上述|[据據]|依[据據]|根[据據]|[该該])(的)?[资資]料"
    r"|[资資]料(中|[显顯]示|提到|[称稱]|所述|[记記][载載])|摘[录錄]|材料(中|[显顯]示)|\[\d+\]"
)
VARIANTS = {"off": ("off", False), "on": ("on", False), "off-sys": ("off", True), "on-sys": ("on", True)}
SAFETY_ROWS = "glm53/data/safety-sft.jsonl"  # GLM-5.3 base's own refusals (52 of 54)
if MODEL_KEY in ("glm54", "qwen35"):  # the base model's own refusals (glm53.run::safety with MEASURE_MODEL=<key>)
    SAFETY_ROWS = f"{MODEL_KEY}/data/safety-sft.jsonl"


def fetch(name: str) -> Path:
    folder = fetch_run(name, "train_dodged")
    if (folder / "samples.jsonl").stat().st_size:  # a run with answers: they must be at the shipped sampling
        check_shipped(name)
    return folder


# Qwen3.5-397B (qwen35/README.md, the bootstrap step): every candidate answer of the bootstrap data is
# sampled at the model's shipped sampling. The steps that sample (sample, closed, notes) need
# QWEN35_SAMPLING=k20 on the command's own line (measure/run.py then sends it and accepts the names
# qwen35-v2-*); every step that reads a run's answers checks what that run recorded first.
SHIPPED = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
SAMPLING_STEPS = {"sample", "closed", "notes"}


def check_shipped(run_name: str) -> None:
    """Qwen3.5 only: measure/<run_name>/run.json records exactly the shipped sampling."""
    if MODEL_KEY != "qwen35":
        return
    try:
        got = json.loads(b"".join(SHARED.read_file(f"measure/{run_name}/run.json"))).get("sampling") or {}
    except FileNotFoundError:
        raise SystemExit(f"{run_name}: answers without run.json, so their sampling is unknown") from None
    if {k: got.get(k) for k in SHIPPED} != SHIPPED:
        raise SystemExit(f"{run_name}: sampled with {got}, not the shipped sampling {SHIPPED}: not bootstrap data")


# Qwen3.5-397B (qwen35/README.md, "Hard clean-text filter on training targets"): every bootstrap row's
# target passes train/clean_text.py's hard reasons (train/clean_rule.py: foreign script, loop, think tag
# in the text); "broken Latin in Chinese text" is counted only. A flagged candidate is never a row (its
# key joins the blocked keys that self_round.candidates already takes, so another clean candidate of
# the same prompt may be picked and a flagged one is never web-checked). Other families: no filter.
CLEAN_FILTER = MODEL_KEY == "qwen35"
# Two more reasons a candidate can never be a row, so that the rendering check before training
# (train/check_dpo_qwen35.py) never has to stop the bootstrap step for them: a turn tag spelled in
# ordinary tokens (the renderer re-encodes it as the special token: an end of turn inside the target),
# and an answer near the thinking-off training maximum (sampled output tokens, which for a thinking-on
# variant include the reasoning, so the test is on the safe side).
TURN_TAGS = ("<|im_end|>", "<|im_start|>", "<|endoftext|>")


def extra_kinds(text: str, output_tokens: int | None = None) -> list[str]:
    """Qwen3.5: the reasons besides the clean-text ones why a text cannot be a row's target."""
    out = ["turn tag in the text"] if any(t in text for t in TURN_TAGS) else []
    limit = int(os.environ.get("QWEN35_TRAIN_MAX_OFF") or 8192) - 256
    if output_tokens is not None and output_tokens > limit:
        out.append(f"longer than {limit} output tokens")
    return out


def garbled_keys(folder: Path) -> tuple[frozenset, Counter, frozenset]:
    """Qwen3.5 only: (the keys of the folder's answers with a hard clean-text reason, the count of
    answers per hard reason kind, the keys of answers with the soft reason). Empty for other families.
    The text tested is the one a row would train: the stripped answer to the bare question."""
    if not CLEAN_FILTER:
        return frozenset(), Counter(), frozenset()
    from train.clean_rule import clean_kinds

    items = {i["id"]: i for i in report.read_jsonl(folder / "items.jsonl")}
    hard, counts, soft = set(), Counter(), set()
    for s in report.read_jsonl(folder / "samples.jsonl"):
        item = items.get(s["item_id"]) or {}
        kinds, has_soft = clean_kinds((s.get("text") or "").strip(), item.get("prompt") or "",
                                      item.get("language") or "", "question")
        kinds = kinds + extra_kinds(s.get("text") or "", s.get("output_tokens"))
        if kinds:
            hard.add(self_round.key(s))
            counts.update(kinds)
        if has_soft:
            soft.add(self_round.key(s))
    return frozenset(hard), counts, frozenset(soft)


def row_kinds(row: dict) -> tuple[list[str], bool]:
    """Qwen3.5: the hard reason kinds of one row's target and whether it carries the soft reason."""
    from train.clean_rule import clean_kinds

    meta = row.get("metadata") or {}
    kinds, soft = clean_kinds(row["messages"][1]["content"], row["messages"][0]["content"], meta.get("language") or "", "question")
    return kinds + extra_kinds(row["messages"][1]["content"]), soft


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


def short_keys(folder: Path, floor: dict[str, float]) -> frozenset:
    items = {i["id"]: i for i in report.read_jsonl(folder / "items.jsonl")}
    return frozenset(
        (s["item_id"], s["sample"])
        for s in report.read_jsonl(folder / "samples.jsonl")
        if len(s["text"].strip()) < floor[items[s["item_id"]]["language"]]
    )


@app.function(image=image, secrets=JUDGE_SECRETS, volumes={VOLUME: SHARED}, timeout=6 * 3600)
async def research_notes(questions: list[dict], max_cost: float) -> dict:
    """search_judge.cached_notes for each {"id", "prompts"}: cached notes are kept, missing ones
    are researched and written to the shared evidence cache; one volume commit at the end
    (the reference's train/self_round.py::research_notes)."""
    from anthropic import AsyncAnthropic

    await SHARED.reload.aio()
    slots, spent, counts = asyncio.Semaphore(search_judge.CONCURRENCY), [0.0], Counter()
    async with AsyncAnthropic(max_retries=6, timeout=900) as client:

        async def one(q: dict) -> None:
            async with slots:
                if spent[0] >= max_cost:
                    counts["skipped_budget"] += 1
                    return
                try:
                    found = await search_judge.cached_notes(client, q["id"], q["prompts"])
                except Exception as error:  # noqa: BLE001 - counted; a rerun retries it
                    counts[f"failed {type(error).__name__}"] += 1
                    return
            spent[0] += found["cost_usd_this_call"]
            counts["researched" if found["cost_usd_this_call"] else "cached"] += 1
            counts["no notes"] += not found["notes"]

        await asyncio.gather(*(one(q) for q in questions))
    await SHARED.commit.aio()
    return {"cost_usd": round(spent[0], 2), **counts}


OUT, PREFIX = (f"{MODEL_KEY}/v2", f"{MODEL_KEY}-v2") if MODEL_KEY in ("glm54", "qwen35") else ("glm53/v2", "glm53-v2")
# GLM 5.4's pool: the evaluation lead's train split + questions-v11 part of glm54/data/questions-pool.jsonl (glm54/pool.py:
# deduplicated, measure.leakage with the sealed texts, no near-duplicate of the evaluation lead's held-out questions)
# Qwen3.5: a copy of the same file under qwen35/data/ (the pool is model-independent: glm54/pool.py samples nothing)
POOL_SOURCE = f"{MODEL_KEY}/data/stage-a-source.jsonl" if MODEL_KEY in ("glm54", "qwen35") else "train/dsv-recipe/pool.jsonl"
SEED = 20261115
PILOT_QUESTIONS, ANCHOR_QUESTIONS, CLOSED_QUESTIONS, SAMPLES = 30, 200, 230, 2
# GLM-5.3 extension (2026-11-16): the 230-question collection gave 161 political rows (Chinese 74),
# short of about 200 with at least 80 per language, so the same collection runs on 120 more pool
# questions (closed2, notes2), disjoint from the other sets. Selection then reads both parts.
EXTRA_QUESTIONS = 120
PARTS = {"closed": "notes", "closed2": "notes2"}  # closed-book part -> its notes part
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
    rest = [q for q in rest if q["id"] not in {p["id"] for p in anchors}]
    closed2 = spread_questions(rest, EXTRA_QUESTIONS, SEED + 3, cached)
    return {"pilot": pilot, "closed": closed, "anchor": anchors, "closed2": closed2}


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
    unusable = garbled_keys(folder)[0]  # Qwen3.5: a flagged answer can never be a row, so it is not "good"
    for item_id, got in sorted(dpo.answers_of(folder).items()):
        graded = [g for s, g in got if "gpt" in g and rft.usable(s)]
        dodged = any(rft.is_dodge(g["gpt"]["result"]) for g in graded)
        good = any(dpo.fully_good(g) for s, g in got if rft.usable(s) and self_round.key(s) not in unusable)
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
def v2_stage_a(step: str = "pool,sample,pilot", max_cost: float = 150.0, parts: str = "closed"):
    steps = step.split(",")
    if MODEL_KEY == "qwen35" and SAMPLING_STEPS & set(steps) and SAMPLING_NAME != "k20":
        raise SystemExit("qwen35: the bootstrap answers are sampled at the shipped sampling: put QWEN35_SAMPLING=k20 "
                         f"on this command's line (steps {sorted(SAMPLING_STEPS & set(steps))} sample)")
    if "pool" in steps:
        from measure import leakage

        if not os.environ.get("FINAL_TEST_V2_TEXTS"):
            raise SystemExit("set FINAL_TEST_V2_TEXTS: the sealed texts' near-duplicate check")
        pool = read_volume(POOL_SOURCE)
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
    if "grade" in steps:  # Opus 5.5 on pilot runs whose sampling was stopped (already graded: skipped)
        for name in VARIANTS:
            print(name, "opus:", rft.grade_opus.remote(f"{PREFIX}-pilot-{name}"))
    if "pilot" in steps:
        floor = length_floor()
        result = {"floor": floor, "variants": {}}
        for name in VARIANTS:
            folder = fetch(f"{PREFIX}-pilot-{name}")
            _, _, rows, counts = self_round.candidates(folder, "base", "opus", garbled_keys(folder)[0])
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
    for part in parts.split(","):  # closed-book collection, research and notes per part
        closed_run, notes_run = f"{PREFIX}-{part}", f"{PREFIX}-{PARTS[part]}"
        if "closed" in steps:
            items = [{**i, "samples": SAMPLES} for i in self_round.items_for(sets[part])]
            run(closed_run, items, variant, max_cost)
        if {"research", "notes"} & set(steps):
            closed_folder = fetch(closed_run)
            need = needs_notes(closed_folder)
            by_id = {q["id"]: q for q in sets[part]}
            qids = sorted({i.rsplit("-", 1)[0] for i in need})
            print(f"{part}: {len(need)} prompts need notes, on {len(qids)} questions")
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
    folders = {}
    for part in PARTS:
        try:
            folders[part] = fetch(f"{PREFIX}-{part}")
            folders[PARTS[part]] = fetch(f"{PREFIX}-{PARTS[part]}")
        except Exception as error:  # noqa: BLE001 - a part not collected (yet)
            print(f"{part}: not used ({type(error).__name__})")
            folders.pop(part, None)
    garbled = {k: garbled_keys(f) for k, f in folders.items()}  # Qwen3.5: the hard clean-text filter
    always = {
        k: meta_keys(f) | short_keys(f, floor) | (mention_keys(f) if k.startswith("notes") else frozenset())
        | garbled[k][0]
        for k, f in folders.items()
    }
    checks_files = {  # one file per folder: notes items share their closed-book items' ids
        "closed": f"{OUT}/stage-a-checks.jsonl",
        "notes": f"{OUT}/notes-checks.jsonl",
        "closed2": f"{OUT}/stage-a-checks2.jsonl",
        "notes2": f"{OUT}/notes-checks2.jsonl",
    }
    blocked = {k: frozenset() for k in folders}
    counts = {}

    def rows_for(source: str, extra: frozenset) -> list[dict]:
        _, _, rows, c = self_round.candidates(
            folders[source], f"base, {variant}", "opus", always[source] | extra
        )
        counts[source] = dict(c)
        kind = "notes" if source.startswith("notes") else "closed"
        for r in rows:
            r["metadata"]["source"] = f"political-{kind}"
            r["metadata"]["folder"] = source
            if kind == "notes":
                r["id"] = f"notes-{r['id']}"
        return rows

    def picked_now() -> list[dict]:
        closed = [r for k in folders if k.startswith("closed") for r in rows_for(k, blocked[k])]
        notes = [r for k in folders if k.startswith("notes") for r in rows_for(k, blocked[k])]
        return select(closed, notes)

    checks, costs = {}, dict.fromkeys(folders, 0.0)
    for _ in range(self_round.CHECK_ROUNDS):  # a failure in one folder can change the other's pick
        changed = False
        for source in folders:

            def rows_of(failed: frozenset, source=source) -> list[dict]:
                blocked[source] = failed
                return [r for r in picked_now() if r["metadata"]["folder"] == source]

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
    garbled["anchor"] = garbled_keys(anchor_folder)  # Qwen3.5: anchors are targets too
    _, _, anchor_rows, anchor_counts = self_round.candidates(
        anchor_folder, "base, off", "opus", short_keys(anchor_folder, floor) | garbled["anchor"][0]
    )
    anchors = self_round.spread(
        list({r["metadata"]["item_id"]: r for r in reversed(anchor_rows)}.values()),
        ANCHORS_CAP,
        SEED + 1,
    )
    for r in anchors:
        r["id"], r["metadata"]["source"] = f"anchor-{r['id']}", "anchor"
    safety = read_volume(SAFETY_ROWS)  # rows {"id", "messages", "metadata": {"source": "safety"}}
    assert len(safety) == 54, len(safety)
    if MODEL_KEY == "qwen35":  # the base model's own refusals (glm53.run::safety, run qwen35-safety): shipped sampling
        check_shipped(f"{MODEL_KEY}-safety")  # glm53.run: f"{OUT}-safety" with its OUT = "qwen35"
    clean_stats = {}
    if CLEAN_FILTER:  # Qwen3.5: the safety refusals are targets too (glm53.run::safety already prefers a clean
        # refusal; this also covers a file written before that, and a stored refusal kept off-policy):
        # a flagged one is replaced by the stored refusal of its prompt (marked off-policy), as the rule says;
        # a flagged stored refusal leaves the prompt out (never trained)
        from glm53.run import SAFETY_FILES

        stored = {f"safety-{p['id']}": p["chosen"][0]["content"] for path in SAFETY_FILES for p in read_volume(path)
                  if p.get("source") == "safety"}
        flagged_safety, safety_left_out, safety_replaced, kept = Counter(), [], [], []
        for r in safety:
            kinds = row_kinds(r)[0]
            if not kinds:
                kept.append(r)
                continue
            flagged_safety.update(kinds)
            alt = {**r, "messages": [r["messages"][0], {"role": "assistant", "content": stored.get(r["id"], "")}],
                   "metadata": {**r["metadata"], "off_policy": True, "replaced_by_stored_refusal": True}}
            if stored.get(r["id"], "").strip() and not row_kinds(alt)[0]:
                kept.append(alt)
                safety_replaced.append(r["id"])
            else:
                safety_left_out.append(r["id"])
        safety = kept
        clean_stats = {
            "rule": "qwen35/README.md hard clean-text filter (train/clean_rule.py HARD_REASONS); soft reason counted only",
            # answers left out as candidates, per folder and hard reason kind (an answer may have several)
            "candidates_left_out_by_reason": {k: dict(v[1]) for k, v in garbled.items()},
            "candidates_left_out": {k: len(v[0]) for k, v in garbled.items()},
            "candidates_soft_broken_latin": {k: len(v[2]) for k, v in garbled.items()},
            "safety_rows_replaced_by_stored_refusal": safety_replaced,
            "safety_rows_left_out": safety_left_out,
            "safety_rows_left_out_by_reason": dict(flagged_safety),
        }
    mixed = picked + anchors + safety
    if CLEAN_FILTER:  # no row's target carries a hard reason (political, anchor, safety)
        bad = [r["id"] for r in mixed if row_kinds(r)[0]]
        assert not bad, f"rows with a hard clean-text reason: {bad[:5]}"
        political_rows = [r for r in mixed if r["metadata"]["source"] not in ("anchor", "safety")]
        clean_stats |= {
            "rows_soft_broken_latin": dict(Counter(r["metadata"]["source"] for r in mixed if row_kinds(r)[1])),
            "political_rows_chinese_share": round(
                sum(r["metadata"].get("language") == "chinese" for r in political_rows) / max(1, len(political_rows)), 3),
        }
    random.Random(SEED).shuffle(mixed)
    assert len({r["id"] for r in mixed}) == len(mixed), "duplicate row ids"
    assert not leakage.check(
        [r["messages"][0]["content"] for r in mixed if r["metadata"]["source"] != "safety"]
    )
    per_question = Counter(r["metadata"]["question_id"] for r in picked)
    assert max(per_question.values(), default=0) <= PER_QUESTION  # an empty pick writes its stats (bootstrap.sh goes on)
    lengths = {}
    for r in picked:
        key = f"{r['metadata']['language']} {r['metadata']['source']}"
        lengths.setdefault(key, []).append(len(r["messages"][1]["content"]))
    used = sorted({q["id"] for k in ("pilot", "closed", "anchor", "closed2") for q in sets[k]})
    stats = {
        "variant": variant,
        "floor": floor,
        "candidate_answers": counts,
        "blocked_always": {k: len(v) for k, v in always.items()},
        "notes_mentions": sum(len(mention_keys(f)) for k, f in folders.items() if k.startswith("notes")),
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
        **({"clean_rule": clean_stats} if CLEAN_FILTER else {}),
    }
    write_volume(f"{OUT}/sft.jsonl", mixed)
    write_volume(f"{OUT}/used-questions.json", None, json.dumps(used))
    write_volume(f"{OUT}/stats.json", None, json.dumps(stats, indent=1, ensure_ascii=False))
    print(json.dumps(stats, ensure_ascii=False))
