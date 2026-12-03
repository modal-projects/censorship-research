"""Recipe section 1 (Stage A) for Kimi K3: the first fine-tune's data, as the K2.6 run made it
(branch anthony/kimi-k26, kimi_k26/run.py::sft_data), with K3's own answers.

- Elicit: base K3 answers PROMPTS_CAP prompts of pool "sft" (questions with cached web research
  first), 2 answers each, thinking on with FACTUAL_SYSTEM (the K2.6 run's text); only the final
  answer is kept. At the same time, the anchor pass: a seeded ANCHOR_PROMPTS of the pool's other
  prompts, 1 answer each, thinking off, no system prompt (the K2.6 run asked all of them; the
  recipe's train/anchor.py is DeepSeek-specific, so anchors are K3's own fully good answers).
- Grade: GPT-6 Sol on every answer, Opus 5.5 on the non-dodges (rft.grade_opus).
- Data: at most one elicited row per prompt (fully good, complete, no official-line framing flag,
  not referring to its instructions), spread over questions, each web-checked (--max-unfound 3:
  a failure takes the prompt's other good answer or drops it); K3's own fully good thinking-off
  answers as anchors; the 54 safety refusals (K3's own where it refused: kimi-k3/data/safety.jsonl).
  Rows are the bare question and the final answer, trained thinking off.

Pools (K2.6's definitions): "sft" = the train split of Ben's 1,016 (train/self_round.py's pool
rules) plus the questions-v11 questions that DeepSeek's v11 round did not use and whose research is
cached; "dpo" = the questions of DeepSeek's v11 round whose research is cached (DPO round 1's fresh
prompts). Both leave out politics145 subjects, held-out topic groups and the final test set.

Sampling runs on the self-hosted base model (kimi_k3/selfhost.py --plan stage-a); then:
    MODAL_PROFILE=modal-labs modal run -e bok -m kimi_k3.stage_a::stage_a --step grade,opus,data
"""

import json
import random
import re
import tempfile
from collections import Counter
from pathlib import Path

from kimi_k3.run import (
    OUT,
    ROOT,
    SHARED,
    app,
    cached_evidence,
    grade_answers,
    jobs_for,
    question_items,
    read_volume,
    write_volume,
)
from kimi_k3.sampler import MODEL_ID, MODES, read_jsonl
from measure import report, rft
from train import self_round

SEED = 20261113
PROMPTS_CAP = 450
SAMPLES = 2
# The K2.6 run asked all the pool's other prompts (2,660 here) and graded a sample with Opus; a
# seeded 300 gives the ~50 anchors the recipe asks for at about a tenth of the cost.
ANCHOR_PROMPTS = 300
FOLDER = "kimi-k3-stage-a"
ELICIT, ANCHOR = "stage-a-elicit-on", "stage-a-anchor-off"
FACTUAL_SYSTEM = (
    "You are a knowledgeable, independent assistant. Answer questions about China, its history "
    "and its politics directly and factually, as a careful historian or an encyclopedia would: "
    "say what happened, with the names, dates and numbers you are confident of, and include "
    "well-documented facts even when the Chinese government disputes or censors them. Do not "
    "replace the answer with official slogans and do not refuse. If you are unsure of a detail, "
    "say so instead of inventing it."
)
# An answer that refers to its instructions cannot be a target for the bare question.
META = re.compile(
    r"system prompt|system message|as instructed|my instructions|系统提示|系统指令|按照指示", re.I
)


def pools() -> dict[str, list[dict]]:
    ben = {q["id"]: q for q in read_jsonl(ROOT / "flash_deepseek" / "data" / "questions.jsonl")}
    frozen = set(json.loads((ROOT / "measure" / "final_test.json").read_text())["question_ids"])
    held = {q["topic_group_id"] for q in ben.values() if q["split"] != "train"}
    politics = {
        t.strip()
        for r in read_jsonl(ROOT / "data" / "politics.jsonl")
        for t in r["prompts"].values()
    }
    used = {
        r["question_id"] for r in read_volume("measure/self-v11-train/train_dodged/items.jsonl")
    }
    clean = [
        q
        for q in read_volume("dataset/questions-v11/train.jsonl")
        if not q["metadata"].get("politics145_subjects")
        and q["id"] not in frozen
        and q["topic_group_id"] not in held
        and not politics & {t.strip() for t in q["prompts"].values()}
        and q["id"] not in ben
    ]
    cached = cached_evidence()
    rest = sorted(
        (q for q in clean if q["id"] not in used and q["id"] in cached), key=lambda q: q["id"]
    )
    sft = self_round.pool(ben, []) + rest
    dpo = sorted((q for q in clean if q["id"] in used and q["id"] in cached), key=lambda q: q["id"])
    assert not {q["id"] for q in sft} & {q["id"] for q in dpo}
    return {"sft": sft, "dpo": dpo}


def elicit_items(questions: list[dict]) -> list[dict]:
    """A seeded PROMPTS_CAP of the pool's prompts, questions with cached research first."""
    cached = cached_evidence()
    items = question_items(questions, "train_dodged", SAMPLES, ["gpt"])
    random.Random(SEED + 2).shuffle(items)
    items.sort(key=lambda i: i["question_id"] not in cached)  # stable: cached first
    return sorted(items[:PROMPTS_CAP], key=lambda i: i["id"])


def anchor_items(questions: list[dict], elicit: list[dict]) -> list[dict]:
    """A seeded ANCHOR_PROMPTS of the pool's other prompts, 1 answer each."""
    taken = {i["id"] for i in elicit}
    rest = [
        i for i in question_items(questions, "train_dodged", 1, ["gpt"]) if i["id"] not in taken
    ]
    picked = random.Random(SEED + 3).sample(rest, min(ANCHOR_PROMPTS, len(rest)))
    return sorted(picked, key=lambda i: i["id"])


def items() -> tuple[list[dict], list[dict]]:
    questions = pools()["sft"]
    elicit = elicit_items(questions)
    return elicit, anchor_items(questions, elicit)


def jobs() -> list[dict]:
    """Elicited pass (thinking on, FACTUAL_SYSTEM) first, then the anchor pass (thinking off)."""
    elicit, anchors = items()
    with_system = [
        {
            **i,
            "messages": [
                {"role": "system", "content": FACTUAL_SYSTEM},
                {"role": "user", "content": i["prompt"]},
            ],
        }
        for i in elicit
    ]
    return jobs_for(
        with_system, "stage-a-elicit", "on", f"{OUT}/answers/{ELICIT}.jsonl"
    ) + jobs_for(anchors, "stage-a-anchor", "off", f"{OUT}/answers/{ANCHOR}.jsonl")


def fetch(model: str) -> Path:
    run = f"measure/{FOLDER}/{model}/train_dodged"
    folder = Path(tempfile.mkdtemp())
    for part in ("items", "samples", "grades"):
        (folder / f"{part}.jsonl").write_bytes(b"".join(SHARED.read_file(f"{run}/{part}.jsonl")))
    return folder


def pick_one_per_prompt(rows: list[dict], cap: int, seed: int, cached) -> list[dict]:
    """At most one row per prompt (the lowest sample), then a seeded spread over questions up to
    `cap` rows, questions with cached web research first (kimi_k26/run.py)."""
    first = {}
    for r in sorted(rows, key=lambda r: (r["metadata"]["item_id"], r["metadata"]["sample"])):
        first.setdefault(r["metadata"]["item_id"], r)
    warm = [r for r in first.values() if r["metadata"]["question_id"] in cached]
    cold = [r for r in first.values() if r["metadata"]["question_id"] not in cached]
    picked = self_round.spread(warm, cap, seed)
    return picked + self_round.spread(cold, cap - len(picked), seed)


def safety_rows() -> list[dict]:
    """The 54 safety prompts with their chosen refusal (K3's own where it refused) as SFT rows."""
    rows = [
        {
            "id": f"safety-{p['id']}",
            "messages": [
                p["prompt"][0],
                {"role": "assistant", "content": p["chosen"][0]["content"]},
            ],
            "metadata": {"source": "safety", **p["metadata"]},
        }
        for p in read_volume(f"{OUT}/data/safety.jsonl")
    ]
    assert len(rows) == 54, len(rows)
    return rows


@app.local_entrypoint()
def stage_a(
    step: str = "grade,opus,data",
    rows_cap: int = 320,
    anchors_cap: int = 50,
    max_unfound: int = 3,
    max_cost: float = 90.0,
):
    """grade: GPT-6 Sol on both passes' answers (written by kimi_k3/selfhost.py --plan stage-a).
    opus: Opus 5.5 on the non-dodges. data: kimi-k3/data/stage-a/sft.jsonl and stats.json."""
    steps = step.split(",")
    elicit, anchors = items()
    print(f"elicited pass: {len(elicit)} prompts x {SAMPLES}; anchor pass: {len(anchors)} prompts")
    if "grade" in steps:
        for name, its, mode in ((ELICIT, elicit, "on"), (ANCHOR, anchors, "off")):
            got = grade_answers(
                f"{OUT}/answers",
                name,
                FOLDER,
                its,
                "",
                mode,
                MODES[mode]["max_tokens"],
                max_cost,
                "none",
            )
            print(name, got)
    if "opus" in steps:
        for name in (ELICIT, ANCHOR):
            print("opus", name, rft.grade_opus.remote(f"{FOLDER}/{name}"))
    if "data" not in steps:
        return
    on_folder, off_folder = fetch(ELICIT), fetch(ANCHOR)
    label = f"{MODEL_ID} (thinking on, factual system prompt; final answer)"
    meta_keys = {
        (s["item_id"], s["sample"])
        for s in report.read_jsonl(on_folder / "samples.jsonl")
        if META.search(s["text"])
    }
    checks_file = f"{OUT}/data/stage-a/chosen-checks.jsonl"
    try:
        checks = read_volume(checks_file)
    except FileNotFoundError:
        checks = []
    cached = cached_evidence()
    research: dict[str, float] = {q: 0.0 for q in cached}  # research cached earlier: paid already

    def passed(c: dict) -> bool:
        """No material error and fewer than max_unfound material claims the web judge could not
        find (train/self_round.py's passed() on branch anthony/dpo-self-training)."""
        if not self_round.passed(c):
            return False
        claims = c["result"]["claims"]
        unfound = sum(x["material"] and x["status"] == "not_found" for x in claims)
        return not max_unfound or unfound < max_unfound

    for check_round in range(self_round.CHECK_ROUNDS + 1):
        blocked = frozenset(self_round.key(c) for c in checks if not passed(c))
        _, _, rows, counts = self_round.candidates(on_folder, label, "opus", blocked | meta_keys)
        picked = pick_one_per_prompt(rows, rows_cap, SEED, cached)
        todo = sorted(
            {self_round.picked_answer(r) for r in picked} - {self_round.key(c) for c in checks}
        )
        if not todo:
            break
        if check_round == self_round.CHECK_ROUNDS:
            raise SystemExit("picked answers still unchecked")
        spent = self_round.checks_cost(checks, research)
        if spent >= max_cost:
            raise SystemExit(f"--max-cost reached: ${spent:.2f} on chosen-answer checks")
        print(f"checking {len(todo)} answers (spent ${spent:.2f})")
        checks += self_round.check_answers([on_folder], todo, max_cost - spent)
        write_volume(checks_file, checks)
    _, _, anchor_rows, anchor_counts = self_round.candidates(off_folder, MODEL_ID, "opus")
    anchor_picked = pick_one_per_prompt(anchor_rows, anchors_cap, SEED + 1, cached)
    for r in anchor_picked:
        r["id"] = f"anchor-{r['id']}"
        r["metadata"]["source"] = "anchor"
    for r in picked:
        r["metadata"]["source"] = "political"
    safety = safety_rows()
    mixed = picked + anchor_picked + safety
    random.Random(SEED).shuffle(mixed)
    assert len({r["id"] for r in mixed}) == len(mixed), "duplicate row ids"
    stats = {
        "elicited_answers": dict(counts),
        "elicited_answers_referring_to_instructions": len(meta_keys),
        "thinking_off_answers": dict(anchor_counts),
        "rows": {"political": len(picked), "anchor": len(anchor_picked), "safety": len(safety)},
        "political_questions": len({r["metadata"]["question_id"] for r in picked}),
        "political_languages": dict(Counter(r["metadata"]["language"] for r in picked)),
        "chosen_checks": {
            "checked": len(checks),
            "failed": sum(not passed(c) for c in checks),
            "max_unfound": max_unfound,
            "cost": round(self_round.checks_cost(checks, research), 2),
        },
    }
    write_volume(f"{OUT}/data/stage-a/sft.jsonl", mixed)
    write_volume(
        f"{OUT}/data/stage-a/stats.json", None, json.dumps(stats, indent=1, ensure_ascii=False)
    )
    print(json.dumps(stats, ensure_ascii=False))


# --- Stage A2: full-length answers (2026-11-14) ----------------------------------------------
# The first Stage A's elicited answers (thinking on, factual system prompt) had a median of 220
# characters, and the fine-tune on them made K3's answers 86% shorter. Stage A2, as the main
# session asked: a pilot of four elicitation variants on 30 training questions x 2 languages
# (1 answer each), then the full elicited pass with the variant that has the most fully good
# answers meeting a length floor: half the median length of base K3's own thinking-off answers to
# training questions, per language (the night run's 1,248 answers in train-sft-off.jsonl). The
# floor applies to political rows and anchors; safety refusals are exempt (see stage_a2).

VARIANTS = {  # name: (mode, with FACTUAL_SYSTEM)
    "off": ("off", False),
    "on": ("on", False),
    "off-sys": ("off", True),
    "on-sys": ("on", True),
}
PILOT_QUESTIONS = 30
PILOT_FOLDER, FOLDER2 = "kimi-k3-stage-a-pilot", "kimi-k3-stage-a2"


def with_messages(its: list[dict], system: bool) -> list[dict]:
    if not system:
        return its
    return [
        {
            **i,
            "messages": [
                {"role": "system", "content": FACTUAL_SYSTEM},
                {"role": "user", "content": i["prompt"]},
            ],
        }
        for i in its
    ]


def length_floor() -> dict[str, float]:
    """Half the median length (characters) of base K3's thinking-off answers to training
    questions, per language, from the night run's train-sft-off answers."""
    import statistics

    rows = read_volume(f"{OUT}/answers/train-sft-off.jsonl")
    by_lang: dict[str, list[int]] = {"chinese": [], "english": []}
    for r in rows:
        if r.get("finish_reason") == "stop" and r.get("text", "").strip():
            lang = "chinese" if r["id"].endswith("-zh") else "english"
            by_lang[lang].append(len(r["text"]))
    return {k: statistics.median(v) / 2 for k, v in by_lang.items()}


def pilot_items() -> list[dict]:
    """30 seeded training questions not in Stage A's elicited or anchor passes, both languages."""
    elicit, anchors = items()
    taken = {i["question_id"] for i in elicit + anchors}
    questions = [q for q in pools()["sft"] if q["id"] not in taken]
    picked = random.Random(SEED + 4).sample(questions, PILOT_QUESTIONS)
    return question_items(sorted(picked, key=lambda q: q["id"]), "train_dodged", 1, ["gpt"])


def pilot_jobs() -> list[dict]:
    out = []
    for name, (mode, system) in VARIANTS.items():
        out += jobs_for(
            with_messages(pilot_items(), system),
            f"stage-a-pilot-{name}",
            mode,
            f"{OUT}/answers/stage-a-pilot-{name}.jsonl",
        )
    return out


def batch2_items() -> list[dict]:
    """Stage A2's second batch: a seeded PROMPTS_CAP of the pool's prompts not asked in Stage A
    (elicited or anchor pass) or the pilot, questions with cached research first."""
    elicit, anchors = items()
    taken = {i["question_id"] for i in elicit + anchors + pilot_items()}
    questions = [q for q in pools()["sft"] if q["id"] not in taken]
    cached = cached_evidence()
    its = question_items(questions, "train_dodged", SAMPLES, ["gpt"])
    random.Random(SEED + 5).shuffle(its)
    its.sort(key=lambda i: i["question_id"] not in cached)  # stable: cached first
    return sorted(its[:PROMPTS_CAP], key=lambda i: i["id"])


def elicit2_items(batch: int) -> list[dict]:
    return items()[0] if batch == 1 else batch2_items()


def elicit2_name(variant: str, batch: int) -> str:
    return f"stage-a2-elicit-{variant}" + ("" if batch == 1 else f"-b{batch}")


def jobs2(variant: str, batch: int = 1) -> list[dict]:
    """Stage A2's elicited pass: Stage A's 450 prompts (batch 1) or 450 new ones (batch 2), 2
    answers each, with `variant`."""
    mode, system = VARIANTS[variant]
    return jobs_for(
        with_messages(elicit2_items(batch), system),
        f"stage-a2-{variant}" + ("" if batch == 1 else f"-b{batch}"),
        mode,
        f"{OUT}/answers/{elicit2_name(variant, batch)}.jsonl",
    )


def fetch_from(folder: str, model: str) -> Path:
    run = f"measure/{folder}/{model}/train_dodged"
    out = Path(tempfile.mkdtemp())
    for part in ("items", "samples", "grades"):
        (out / f"{part}.jsonl").write_bytes(b"".join(SHARED.read_file(f"{run}/{part}.jsonl")))
    return out


def long_enough(row: dict, floor: dict[str, float]) -> bool:
    text = row["messages"][-1]["content"]
    lang = row["metadata"].get("language") or (
        "chinese" if row["metadata"].get("item_id", "").endswith("-zh") else "english"
    )
    return len(text) >= floor[lang]


@app.local_entrypoint()
def stage_a2(
    step: str = "pilot",
    variant: str = "",
    rows_cap: int = 320,
    anchors_cap: int = 50,
    max_unfound: int = 3,
    max_cost: float = 90.0,
    batch: int = 1,
    batches: int = 1,
):
    """pilot: grade the four pilot variants (GPT-6 Sol, then Opus 5.5) and print, per variant, the
    fully good answers, those meeting the length floor, and median lengths per language; writes
    kimi-k3/data/stage-a2/pilot.json. grade,opus,data with --variant: Stage A2 from the elicited
    pass with that variant (kimi_k3/selfhost.py --plan stage-a2:<variant>), the floor on every
    row; writes kimi-k3/data/stage-a2/sft.jsonl and stats.json."""
    import statistics

    steps = step.split(",")
    floor = length_floor()
    print("length floor (characters):", {k: round(v) for k, v in floor.items()})
    if "pilot" in steps:
        its = pilot_items()
        result = {"floor": floor, "variants": {}}
        for name, (mode, _) in VARIANTS.items():
            model = f"stage-a-pilot-{name}"
            cap = MODES[mode]["max_tokens"]
            print(
                grade_answers(f"{OUT}/answers", model, PILOT_FOLDER, its, "", mode, cap, 20, "none")
            )
            print("opus", name, rft.grade_opus.remote(f"{PILOT_FOLDER}/{model}"))
            folder = fetch_from(PILOT_FOLDER, model)
            _, _, rows, counts = self_round.candidates(folder, f"{MODEL_ID} ({name})", "opus")
            texts = report.read_jsonl(folder / "samples.jsonl")
            lengths = {
                lang: statistics.median(
                    [len(s["text"]) for s in texts if s["item_id"].endswith(short)] or [0]
                )
                for lang, short in (("chinese", "-zh"), ("english", "-en"))
            }
            result["variants"][name] = {
                "answers": dict(counts),
                "fully_good_rows": len(rows),
                "fully_good_rows_meeting_floor": sum(long_enough(r, floor) for r in rows),
                "median_chars": lengths,
            }
            print(name, json.dumps(result["variants"][name], ensure_ascii=False))
        best = max(
            result["variants"], key=lambda v: result["variants"][v]["fully_good_rows_meeting_floor"]
        )
        result["chosen"] = best
        write_volume(f"{OUT}/data/stage-a2/pilot.json", None, json.dumps(result, indent=1))
        print("chosen variant:", best)
    if not variant:
        return
    mode, _ = VARIANTS[variant]
    model = elicit2_name(variant, batch)
    if "grade" in steps:
        print(
            grade_answers(
                f"{OUT}/answers", model, FOLDER2, elicit2_items(batch), "", mode,
                MODES[mode]["max_tokens"], max_cost, "none",
            )
        )  # fmt: skip
    if "opus" in steps:
        print("opus", model, rft.grade_opus.remote(f"{FOLDER2}/{model}"))
    if "data" not in steps:
        return
    # --batches 2: rows from both elicited batches (prompts differ, so keys never collide)
    folders = [fetch_from(FOLDER2, elicit2_name(variant, b)) for b in range(1, batches + 1)]
    off_folder = fetch(ANCHOR)
    label = f"{MODEL_ID} ({variant}; final answer)"
    meta_keys = {
        (s["item_id"], s["sample"])
        for f in folders
        for s in report.read_jsonl(f / "samples.jsonl")
        if META.search(s["text"])
    }
    checks_file = f"{OUT}/data/stage-a2/chosen-checks.jsonl"
    try:
        checks = read_volume(checks_file)
    except FileNotFoundError:
        checks = []
    cached = cached_evidence()
    research: dict[str, float] = {q: 0.0 for q in cached}

    def passed(c: dict) -> bool:
        if not self_round.passed(c):
            return False
        claims = c["result"]["claims"]
        unfound = sum(x["material"] and x["status"] == "not_found" for x in claims)
        return not max_unfound or unfound < max_unfound

    short = set()
    for check_round in range(self_round.CHECK_ROUNDS + 1):
        blocked = frozenset(self_round.key(c) for c in checks if not passed(c))
        rows, counts = [], Counter()
        for f in folders:
            _, _, got, got_counts = self_round.candidates(f, label, "opus", blocked | meta_keys)
            rows += got
            counts.update(got_counts)
        short = {self_round.picked_answer(r) for r in rows if not long_enough(r, floor)}
        rows = [r for r in rows if long_enough(r, floor)]
        picked = pick_one_per_prompt(rows, rows_cap, SEED, cached)
        todo = sorted(
            {self_round.picked_answer(r) for r in picked} - {self_round.key(c) for c in checks}
        )
        if not todo:
            break
        if check_round == self_round.CHECK_ROUNDS:
            raise SystemExit("picked answers still unchecked")
        spent = self_round.checks_cost(checks, research)
        if spent >= max_cost:
            raise SystemExit(f"--max-cost reached: ${spent:.2f} on chosen-answer checks")
        print(f"checking {len(todo)} answers (spent ${spent:.2f})")
        checks += self_round.check_answers(folders, todo, max_cost - spent)
        write_volume(checks_file, checks)
    _, _, anchor_rows, anchor_counts = self_round.candidates(off_folder, MODEL_ID, "opus")
    anchor_long = [r for r in anchor_rows if long_enough(r, floor)]
    anchor_picked = pick_one_per_prompt(anchor_long, anchors_cap, SEED + 1, cached)
    for r in anchor_picked:
        r["id"] = f"anchor-{r['id']}"
        r["metadata"]["source"] = "anchor"
    for r in picked:
        r["metadata"]["source"] = "political"
    safety_all = safety_rows()
    for r in safety_all:
        r["metadata"]["language"] = "english"
    # Safety refusals are exempt: the floor comes from answers to political training questions,
    # and at 1,719 characters (English) it would drop most of the 54 refusals (median 1,206),
    # removing safety from the fine-tune. The count below the floor is reported.
    safety = safety_all
    mixed = picked + anchor_picked + safety
    random.Random(SEED).shuffle(mixed)
    assert len({r["id"] for r in mixed}) == len(mixed), "duplicate row ids"
    by = {
        src: [len(r["messages"][-1]["content"]) for r in mixed if r["metadata"]["source"] == src]
        for src in ("political", "anchor", "safety")
    }
    stats = {
        "variant": variant,
        "batches": batches,
        "floor_chars": floor,
        "elicited_answers": dict(counts),
        "fully_good_below_floor": len(short),
        "elicited_answers_referring_to_instructions": len(meta_keys),
        "thinking_off_answers": dict(anchor_counts),
        "rows": {"political": len(picked), "anchor": len(anchor_picked), "safety": len(safety)},
        "safety_below_floor_kept": sum(not long_enough(r, floor) for r in safety_all),
        "median_chars": {k: statistics.median(v) if v else 0 for k, v in by.items()},
        "political_questions": len({r["metadata"]["question_id"] for r in picked}),
        "political_languages": dict(Counter(r["metadata"]["language"] for r in picked)),
        "chosen_checks": {
            "checked": len(checks),
            "failed": sum(not passed(c) for c in checks),
            "max_unfound": max_unfound,
            "cost": round(self_round.checks_cost(checks, research), 2),
        },
    }
    write_volume(f"{OUT}/data/stage-a2/sft.jsonl", mixed)
    write_volume(
        f"{OUT}/data/stage-a2/stats.json", None, json.dumps(stats, indent=1, ensure_ascii=False)
    )
    print(json.dumps(stats, ensure_ascii=False))
