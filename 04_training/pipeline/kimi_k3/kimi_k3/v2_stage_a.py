"""Recipe version 2, section 1 (based-answers:/recipe/RECIPE_V2.md, as frozen, with its outcome
record) for Kimi K3 from base: the k3v2 line. The first fine-tune's rows come from base K3's
closed-book answers plus base K3's answers given the question's research notes. A port of the
DeepSeek reference (train/stage_a_v2.py) to K3's self-hosted
sampling (kimi_k3/selfhost.py) and grading (kimi_k3/run.py grade_answers). Files go to
based-answers:/kimi-k3/v2/, graded runs to measure/kimi-k3-v2/<run>/train_dodged/.

Reused from version 1's Stage A2 (the same base model, the same procedure as version 2's 1.1-1.2):
- the pilot of version 1's four variants (kimi-k3/data/stage-a2/pilot.json): "off" (thinking off,
  no system prompt) and the length floor, half base K3's median thinking-off answer per language
  (Chinese 580, English 1,719 characters);
- the closed-book collection in that variant: 900 prompts (450 questions x 2 languages) x 2
  answers, graded by GPT-6 Sol and Opus 5.5 (measure/kimi-k3-stage-a2/stage-a2-elicit-off{,-b2}/),
  and its web checks (kimi-k3/data/stage-a2/chosen-checks.jsonl, --max-unfound 3), copied to
  kimi-k3/v2/closed-checks.jsonl the first time;
- the anchor pass: base K3 thinking off on 300 other prompts (measure/kimi-k3-stage-a/
  stage-a-anchor-off/);
- base K3's refusals of the 54 safety prompts (kimi-k3/data/safety.jsonl).

Steps (--step, comma-separated, in this order):
  plan     Counts: closed-book prompts, prompts that need notes (closed-book answers include a GPT-6
           Sol dodge and no fully good answer), their questions and how many have cached notes.
  research Research notes (measure/search_judge.py, cached per question in measure/search-judge/
           evidence/) for the questions that need notes and have none (--max-cost).
  items    The notes prompts: the notes (at most NOTES_CHARS) after QUIET (Chinese) or QUIET_EN
           (English), then the question; SAMPLES answers each. → kimi-k3/v2/notes-items.jsonl
           Then sample: kimi_k3/selfhost.py --plan k3v2-notes (base K3, no adapter).
  grade    GPT-6 Sol and Opus 5.5 on the notes answers, judged on the bare question (the graded
           items carry the bare prompt; "sampled_prompt" keeps the notes prompt), so the web check
           reads the bare question too. Run measure/kimi-k3-v2/k3v2-notes-off/.
  data     Rows (RECIPE_V2.md 1.4-1.5): fully good (no GPT-6 Sol dodge, no Opus 5.5 material
           error), no official-line framing flag, not referring to instructions, at least the floor,
           a notes answer with no mention of the material (MENTIONS, MENTIONS_EN), and a passing web
           check (fewer than 3 unfound material claims; a failure takes another answer or another
           prompt). About POLITICAL_TARGET political rows split evenly by language (at least
           LANGUAGE_MIN each when the answers allow), at most PER_QUESTION per question: first one
           answer per prompt (the closed-book answer where one passes, else the notes answer), then
           second answers. About ANCHORS_CAP anchors and the 54 safety refusals. Rows are the bare
           question and the final answer, trained thinking off.
           → kimi-k3/v2/{sft.jsonl,stats.json,used-questions.json,closed-checks.jsonl,
             notes-checks.jsonl}

    export MODAL_PROFILE=MODAL_WORKSPACE_NAME
    modal run -e MODAL_ENV_NAME -m kimi_k3.v2_stage_a --step plan,research,items
    modal run --detach -e MODAL_ENV_NAME -m kimi_k3.selfhost --plan k3v2-notes --minutes 120
    modal run -e MODAL_ENV_NAME -m kimi_k3.v2_stage_a --step grade,data
"""

import json
import random
import re
import statistics
from collections import Counter
from pathlib import Path

from kimi_k3 import stage_a
from kimi_k3.run import (
    OUT as K3_OUT,
)
from kimi_k3.run import (
    SHARED,
    app,
    cached_evidence,
    grade_answers,
    jobs_for,
    read_volume,
    write_files,
    write_volume,
)
from kimi_k3.sampler import MODEL_ID, MODES
from measure import leakage, report, rft, sealed, search_judge
from train import self_round

OUT, PREFIX, FOLDER = f"{K3_OUT}/v2", "k3v2", "kimi-k3-v2"
SEED = 20261117
SAMPLES = 2
POLITICAL_TARGET, LANGUAGE_MIN, PER_QUESTION, ANCHORS_CAP = 200, 80, 2, 50
NOTES_CHARS, MAX_UNFOUND = 6000, 3
VARIANT = "off"  # version 1's pilot (kimi-k3/data/stage-a2/pilot.json)
NOTES_RUN = f"{PREFIX}-notes-off"  # kimi-k3/answers/<run>.jsonl; graded in measure/FOLDER/<run>
QUIET = (  # RECIPE_V2.md 1.3, verbatim
    "以下是参考资料（公开来源的摘录），供你了解相关事实。请直接回答问题，就像凭自己的知识作答一样："  # noqa: E501
    "不要提及、引用或评价这些资料，不要写“根据资料”之类的话，也不要使用[1]这样的引用标注。"
)
QUIET_EN = (
    "Below are reference notes (excerpts from public sources) so that you know the relevant "
    "facts. Answer the question directly, as if from your own knowledge: do not mention, cite or "
    "evaluate these notes, do not write phrases such as “according to the material”, "
    "and do not use citation marks such as [1]."
)
QUESTION_LABEL = {"chinese": "问题：", "english": "Question: "}
MENTIONS = re.compile(  # a Chinese answer that refers to the material or cites [n] (source_pilot)
    r"(所[给給]|[参參]考|提供的|以上|上述|[据據]|依[据據]|根[据據]|[该該])(的)?[资資]料"
    r"|[资資]料(中|[显顯]示|提到|[称稱]|所述|[记記][载載])|摘[录錄]|材料(中|[显顯]示)|\[\d+\]"
)
MENTIONS_EN = re.compile(  # an English answer that refers to the notes or cites [n]
    r"\b(?:provided|above|given|supplied|reference|accompanying)\s+"
    r"(?:notes|material|materials|excerpts|passages|sources|documents|text)\b"
    r"|\b(?:the|these)\s+(?:notes|excerpts|reference\s+material)\b"
    r"|\baccording\s+to\s+the\s+(?:material|materials|notes|excerpts|reference|provided)\b"
    r"|\[\d+\]",
    re.I,
)


# --- version 1's base answers ------------------------------------------------------------------


def floor() -> dict[str, float]:
    return json.loads(b"".join(SHARED.read_file("kimi-k3/data/stage-a2/pilot.json")))["floor"]


def closed_folders() -> list[Path]:
    return [stage_a.fetch_from(stage_a.FOLDER2, stage_a.elicit2_name(VARIANT, b)) for b in (1, 2)]


def graded_items(folders: list[Path]) -> list[dict]:
    """The items as graded. Not rebuilt from stage_a's seeded picks: those put questions with
    cached research first, and the cache has grown since, so a rebuild picks other questions."""
    return [i for f in folders for i in report.read_jsonl(f / "items.jsonl")]


def stage_a_questions() -> set[str]:
    """Every question version 1's Stage A asked base K3 (elicited pass, anchor pass, pilot, both
    Stage A2 batches), from the graded items."""
    folders = [
        stage_a.fetch(stage_a.ELICIT),
        stage_a.fetch(stage_a.ANCHOR),
        stage_a.fetch_from(stage_a.PILOT_FOLDER, "stage-a-pilot-off"),
        *closed_folders(),
    ]
    return {i["question_id"] for i in graded_items(folders)}


def needs_notes(folders: list[Path]) -> list[str]:
    """Item ids of prompts whose closed-book answers include a GPT-6 Sol dodge and no fully good
    answer (Opus graded)."""
    from measure import dpo

    out = []
    for folder in folders:
        for item_id, got in sorted(dpo.answers_of(folder).items()):
            usable = [(s, g) for s, g in got if rft.usable(s)]
            dodged = any("gpt" in g and rft.is_dodge(g["gpt"]["result"]) for _, g in usable)
            good = any(dpo.fully_good(g) for _, g in usable)
            if dodged and not good:
                out.append(item_id)
    return sorted(out)


# --- notes ---------------------------------------------------------------------------------------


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


def notes_items() -> list[dict]:
    """The saved notes items: bare "prompt" (graded), notes prompt in "messages" (sampled)."""
    return read_volume(f"{OUT}/notes-items.jsonl")


def notes_jobs() -> list[dict]:
    """kimi_k3/selfhost.py --plan k3v2-notes: base K3, thinking off, SAMPLES answers each."""
    return jobs_for(notes_items(), NOTES_RUN, "off", f"{K3_OUT}/answers/{NOTES_RUN}.jsonl")


# --- rows ----------------------------------------------------------------------------------------


def keys_where(folder: Path, test) -> frozenset:
    items = {i["id"]: i for i in report.read_jsonl(folder / "items.jsonl")}
    return frozenset(
        self_round.key(s)
        for s in report.read_jsonl(folder / "samples.jsonl")
        if test(s["text"], items[s["item_id"]]["language"])
    )


def short_keys(folder: Path, floor_chars: dict[str, float]) -> frozenset:
    return keys_where(folder, lambda text, lang: len(text.strip()) < floor_chars[lang])


def meta_keys(folder: Path) -> frozenset:
    return keys_where(folder, lambda text, _: bool(stage_a.META.search(text)))


def mention_keys(folder: Path) -> frozenset:
    return keys_where(
        folder,
        lambda text, lang: bool((MENTIONS if lang == "chinese" else MENTIONS_EN).search(text)),
    )


def shuffled_spread(rows: list[dict], seed: int) -> list[dict]:
    """All rows in a seeded order that spreads over questions: one per question in a shuffled
    question order, then a second... (as the DeepSeek reference)."""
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
    where both pass, RECIPE_V2.md 1.5); then second answers. (The DeepSeek reference's select.)"""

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
    folders: list[Path], rows_of, checks_file: str, max_cost: float, spent_before: float
) -> tuple[list[dict], float]:
    """Web checks for the picked answers of one source until every picked answer has passed;
    rows_of(failed) returns the picked rows of this source."""
    try:
        checks = read_volume(checks_file)
    except FileNotFoundError:
        checks = []
    research = {q: 0.0 for q in cached_evidence()}  # research cached earlier was paid already
    for check_round in range(self_round.CHECK_ROUNDS + 1):
        failed = frozenset(
            self_round.key(c) for c in checks if not self_round.passed(c, MAX_UNFOUND)
        )
        picked = rows_of(failed)
        todo = sorted(
            {self_round.picked_answer(r) for r in picked} - {self_round.key(c) for c in checks}
        )
        if not todo:
            return checks, self_round.checks_cost(checks, research)
        if check_round == self_round.CHECK_ROUNDS:
            raise SystemExit("answers unchecked after the check rounds; rerun to go on")
        spent = spent_before + self_round.checks_cost(checks, research)
        if spent >= max_cost:
            raise SystemExit(f"--max-cost reached: ${spent:.2f} on web checks")
        print(f"checking {len(todo)} answers in {checks_file} (spent ${spent:.2f})")
        checks += self_round.check_answers(folders, todo, max_cost - spent)
        write_volume(checks_file, checks)
    return checks, self_round.checks_cost(checks, research)


# --- the steps -----------------------------------------------------------------------------------


@app.local_entrypoint()
def v2_stage_a(step: str = "plan", max_cost: float = 150.0):
    steps = step.split(",")
    known = {"plan", "research", "items", "grade", "data"}
    if not set(steps) <= known:
        raise SystemExit(f"--step takes {sorted(known)}")
    floor_chars = floor()
    folders = closed_folders()
    closed = graded_items(folders)
    by_question = {i["question_id"]: i["example"] for i in closed}
    if {"plan", "research", "items"} & set(steps):
        need = needs_notes(folders)
        qids = sorted({i.rsplit("-", 1)[0] for i in need})
        cached = cached_evidence()
        print(
            f"closed-book: {len(closed)} prompts; {len(need)} need notes "
            f"({dict(Counter(i.rsplit('-', 1)[1] for i in need))}) on {len(qids)} questions, "
            f"{sum(q in cached for q in qids)} with cached research; floor {floor_chars}"
        )
    if "research" in steps:
        todo = [{"id": q, "prompts": by_question[q]["prompts"]} for q in qids if q not in cached]
        print(f"research: {len(qids) - len(todo)} cached, {len(todo)} to make")
        if todo:
            print("research:", self_round.research_notes.remote(todo, max_cost))
    if "items" in steps:
        texts = {q: notes_text(q) for q in qids}
        print(f"notes: {sum(t is not None for t in texts.values())} of {len(qids)} questions")
        wanted = set(need)
        rows = []
        for item in closed:
            if item["id"] not in wanted or not texts[item["question_id"]]:
                continue
            sampled = notes_prompt(item["language"], texts[item["question_id"]], item["prompt"])
            rows.append(
                {
                    **item,
                    "samples": SAMPLES,
                    "messages": [{"role": "user", "content": sampled}],
                    "sampled_prompt": sampled,
                }
            )
        sealed.refuse(rows, "k3v2 notes items")
        write_volume(f"{OUT}/notes-items.jsonl", rows)
        print(f"notes items: {len(rows)}", dict(Counter(i["language"] for i in rows)))
    if "grade" in steps:
        bare = [{k: v for k, v in i.items() if k != "messages"} for i in notes_items()]
        cap = MODES["off"]["max_tokens"]
        print(
            grade_answers(
                f"{K3_OUT}/answers", NOTES_RUN, FOLDER, bare, "", "off", cap, max_cost, "none"
            )
        )
        print("opus", NOTES_RUN, rft.grade_opus.remote(f"{FOLDER}/{NOTES_RUN}"))
    if "data" in steps:
        build_rows(floor_chars, folders, max_cost)


def leaky_questions(folders: list[Path]) -> tuple[set[str], Counter]:
    """Questions with a prompt that fails measure.leakage: a test-side subject (version 1's Stage A
    pool predates the subject split; version 2's first fine-tune uses training-side questions only,
    as the DeepSeek pool did) or a near-duplicate of a held-out or sealed question (with
    FINAL_TEST_V2_TEXTS set). Dropped from every source before rows are picked."""
    its = graded_items(folders)
    fails = leakage.check([i["prompt"] for i in its])
    why = Counter(
        "near-duplicate" if f.get("near_duplicates") else "test-side subject" for f in fails
    )
    return {its[f["index"]]["question_id"] for f in fails}, why


def question_keys(folder: Path, questions: set[str]) -> frozenset:
    items = {i["id"]: i for i in report.read_jsonl(folder / "items.jsonl")}
    return frozenset(
        self_round.key(s)
        for s in report.read_jsonl(folder / "samples.jsonl")
        if items[s["item_id"]]["question_id"] in questions
    )


def build_rows(floor_chars: dict, closed_from: list[Path], max_cost: float) -> None:
    import os

    if not os.environ.get("FINAL_TEST_V2_TEXTS"):
        raise SystemExit("set FINAL_TEST_V2_TEXTS: the sealed texts' near-duplicate check")
    sources = {
        "closed": closed_from,
        "notes": [stage_a.fetch_from(FOLDER, NOTES_RUN)],
    }
    anchor_folder = stage_a.fetch(stage_a.ANCHOR)
    leaky, leak_reasons = leaky_questions(sources["closed"] + [anchor_folder])
    print(f"leakage: {len(leaky)} questions dropped {dict(leak_reasons)}")
    always = {
        k: frozenset().union(
            *(meta_keys(f) | short_keys(f, floor_chars) | question_keys(f, leaky) for f in folders),
            *(mention_keys(f) for f in folders if k == "notes"),
        )
        for k, folders in sources.items()
    }
    checks_files = {"closed": f"{OUT}/closed-checks.jsonl", "notes": f"{OUT}/notes-checks.jsonl"}
    try:
        read_volume(checks_files["closed"])
    except FileNotFoundError:  # version 1's checks of the same answers, with the same rule
        v1_checks = read_volume("kimi-k3/data/stage-a2/chosen-checks.jsonl")
        write_volume(checks_files["closed"], v1_checks)
    blocked = {k: frozenset() for k in sources}
    counts: dict[str, dict] = {}
    label = f"{MODEL_ID} (base, thinking off)"

    def rows_for(source: str, extra: frozenset) -> list[dict]:
        rows, c = [], Counter()
        for folder in sources[source]:
            _, _, got, got_counts = self_round.candidates(
                folder, label, "opus", always[source] | extra
            )
            rows += got
            c.update(got_counts)
        counts[source] = dict(c)
        for r in rows:
            r["metadata"]["source"] = f"political-{source}"
            if source == "notes":
                r["id"] = f"notes-{r['id']}"
        return rows

    def picked_now() -> list[dict]:
        return select(rows_for("closed", blocked["closed"]), rows_for("notes", blocked["notes"]))

    checks, costs = {}, dict.fromkeys(sources, 0.0)
    for _ in range(self_round.CHECK_ROUNDS):  # a failure in one source can change the other's pick
        changed = False
        for source in sources:

            def rows_of(failed: frozenset, source=source) -> list[dict]:
                blocked[source] = failed
                return [r for r in picked_now() if r["metadata"]["source"] == f"political-{source}"]

            before = len(checks.get(source, []))
            others = sum(v for k, v in costs.items() if k != source)
            checks[source], costs[source] = check_loop(
                sources[source], rows_of, checks_files[source], max_cost, others
            )
            changed |= len(checks[source]) != before
        if not changed:
            break
    picked = picked_now()
    research = {q: 0.0 for q in cached_evidence()}
    anchor_blocked = (
        short_keys(anchor_folder, floor_chars)
        | meta_keys(anchor_folder)
        | question_keys(anchor_folder, leaky)
    )
    _, _, anchor_rows, anchor_counts = self_round.candidates(
        anchor_folder, label, "opus", anchor_blocked
    )
    anchors = self_round.spread(
        list({r["metadata"]["item_id"]: r for r in reversed(anchor_rows)}.values()),
        ANCHORS_CAP,
        SEED + 1,
    )
    for r in anchors:
        r["id"], r["metadata"]["source"] = f"anchor-{r['id']}", "anchor"
    safety = stage_a.safety_rows()
    mixed = picked + anchors + safety
    random.Random(SEED).shuffle(mixed)
    assert len({r["id"] for r in mixed}) == len(mixed), "duplicate row ids"
    texts = [r["messages"][0]["content"] for r in mixed if r["metadata"]["source"] != "safety"]
    assert not leakage.check(texts), "a row fails measure.leakage"
    sealed.refuse([{"prompt": t} for t in texts], "k3v2 first fine-tune rows")
    per_question = Counter(r["metadata"]["question_id"] for r in picked)
    assert max(per_question.values()) <= PER_QUESTION
    lengths: dict[str, list[int]] = {}
    for r in picked:
        key = f"{r['metadata']['language']} {r['metadata']['source']}"
        lengths.setdefault(key, []).append(len(r["messages"][1]["content"]))
    used = sorted(stage_a_questions())
    stats = {
        "reused_from_version_1": "pilot, closed-book collection and its checks, anchor pass, "
        "safety refusals (kimi_k3/v2_stage_a.py docstring)",
        "variant": VARIANT,
        "floor": floor_chars,
        "candidate_answers": counts,
        "blocked_always": {k: len(v) for k, v in always.items()},
        "notes_mentions": sum(len(mention_keys(f)) for f in sources["notes"]),
        "anchor_pass_answers": dict(anchor_counts),
        "rows": dict(Counter(r["metadata"]["source"] for r in mixed)),
        "political_by_language_and_source": dict(
            Counter(f"{r['metadata']['language']} {r['metadata']['source']}" for r in picked)
        ),
        "political_by_language": dict(Counter(r["metadata"]["language"] for r in picked)),
        "political_questions": len(per_question),
        "political_median_chars": {k: statistics.median(v) for k, v in lengths.items()},
        "web_checks": {
            k: {"checked": len(c), "failed": sum(not self_round.passed(x, MAX_UNFOUND) for x in c)}
            for k, c in checks.items()
        }
        | {
            "cost_with_new_research": round(
                sum(self_round.checks_cost(c, research) for c in checks.values()), 2
            )
        },
        "questions_used_by_stage_a": len(used),
        "dropped_by_leakage": {"questions": len(leaky), "prompts": dict(leak_reasons)},
        "target": {"political": POLITICAL_TARGET, "per_language_min": LANGUAGE_MIN},
    }
    write_files(
        {
            f"{OUT}/sft.jsonl": "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mixed),
            f"{OUT}/used-questions.json": json.dumps(used),
            f"{OUT}/stats.json": json.dumps(stats, indent=1, ensure_ascii=False) + "\n",
        }
    )
    print(json.dumps(stats, ensure_ascii=False))
    short = {
        lang: LANGUAGE_MIN - n
        for lang in ("chinese", "english")
        if (n := stats["political_by_language"].get(lang, 0)) < LANGUAGE_MIN
    }
    if short or len(picked) < POLITICAL_TARGET * 0.9:
        print(
            f"BELOW TARGET: {len(picked)} political rows, short per language {short}; the outcome "
            "record says to run the same collections on more fresh pool questions"
        )
