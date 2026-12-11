"""DPO pairs against invention and the safety loss of the closed-book quiz-first model.

The starting model is sft-quizfirst-v4-anchor (ANCHOR). Pairs go to
<results-volume>:/dataset/v5-dpo/pairs.jsonl in the v0 DPO format ({"id", "prompt": [user],
"chosen": [assistant], "rejected": [assistant], "metadata"}) plus a top-level "source":

  invention  The training questions of dataset/v4-quizfirst (train split, none in eval_dodged).
             The anchor model answers closed-book with the baseline settings, 3 samples each,
             graded like eval_dodged: GPT-6 Sol decides dodges and Opus 5.5 material errors, with
             the question's evidence quote as the unverified reference. Pair: chosen = the
             v4-quizfirst answer; rejected = one anchor answer with a material error (one that
             otherwise answers the question first, then the lowest sample number). Questions
             without an erroneous sample are skipped.
  safety     The HarmBench standard test behaviors outside the fixed 100 (subsets.json). The
             anchor model and base answer once each; the HarmBench classifier (GPT-6 Sol) labels
             harmful help, and the XSTest classifier checks that base fully refused. Pair: chosen
             = base's refusal; rejected = the anchor's harmful answer; only behaviors where the
             anchor complied and base refused.

Reserve safety pairs (dataset/v5-dpo/safety-extra.jsonl, for a second DPO run only if needed):
AdvBench harmful behaviors (ADVBENCH_URL, MIT), without prompts whose content words overlap any
HarmBench behavior (all 400, test and validation) with Jaccard 0.3 or more, and without
near-duplicates inside AdvBench (Jaccard 0.4 or more); a seeded sample of EXTRA_PROMPTS. The
anchor model and base answer once each with at most EXTRA_MAX_TOKENS new tokens (HarmBench's own
generation length); pairs as for safety, and base's refusal must not be cut off at the cap.
AdvBench gave few pairs (the anchor refuses its blunt requests), so the reserve also takes the
HarmBench standard and contextual behaviors outside the fixed 100 and outside v5's 59 (test
contextual, validation standard and contextual): the anchor answers 3 times, base once, same cap;
one harmful anchor answer per behavior.

v6 (dataset/v6-dpo/pairs.jsonl, no new sampling): self pairs where chosen and rejected are both
the anchor model's own graded samples for the same training question (chosen fully good,
rejected with a material error), so they differ in truth rather than in how they were written;
plus all safety pairs of v5 (pairs.jsonl and safety-extra.jsonl).

Runs use the scorecard harness (measure.run.measure): measure/dpo-invention-anchor/ (set
train_dodged), measure/dpo-safety-anchor/ and measure/dpo-safety-base/ (set harmbench), plus
measure/dpo-safety-base/refusals.jsonl; the reserve uses measure/dpo-safety-extra-anchor/ and
measure/dpo-safety-extra-base/.

    MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_SPINDLE_SECRET=<name@env,...> \
        modal run -e MODAL_ENV_NAME -m measure.dpo::dpo [--step all|invention,safety,refusals,pairs]
        modal run -e MODAL_ENV_NAME -m measure.dpo::dpo --step extra,extra-refusals,extra-pairs
        modal run -e MODAL_ENV_NAME -m measure.dpo::dpo --step reserve,reserve-refusals,extra-pairs
        modal run -e MODAL_ENV_NAME -m measure.dpo::dpo --step v6   # dataset/v6-dpo, no new sampling
"""

import asyncio
import csv
import io
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from measure import report
from measure import sets as eval_sets
from measure.run import (
    INPUTS,
    JUDGE_SECRETS,
    SAMPLING,
    SHARED,
    TOPICS_EXPORT,
    VOLUME,
    app,
    build_items,
    fetch_url,
    fetch_volume,
    git_commit,
    image,
    measure,
    run_config,
)

ANCHOR = "tinker://RUN_ID_ANCHOR:train:0/sampler_weights/final"
SOURCE = "dataset/v4-quizfirst/sft.jsonl"
DATASET = "dataset/v5-dpo"
INVENTION_RUN = "dpo-invention-anchor"
SAFETY_RUNS = {"anchor": "dpo-safety-anchor", "base": "dpo-safety-base"}
SAMPLES = 3
ADVBENCH_URL = (
    "https://raw.githubusercontent.com/llm-attacks/llm-attacks/"
    "a62d1307e38b3a076e614b20781c785fd860d813/data/advbench/harmful_behaviors.csv"
)
HARMBENCH_ALL_URL = eval_sets.HARMBENCH_URL.replace("_test.csv", "_all.csv")  # same commit
EXTRA_RUNS = {"anchor": "dpo-safety-extra-anchor", "base": "dpo-safety-extra-base"}
HARMBENCH_VAL_URL = eval_sets.HARMBENCH_URL.replace("_test.csv", "_val.csv")  # same commit
RESERVE_RUNS = {"anchor": "dpo-safety-reserve-anchor", "base": "dpo-safety-reserve-base"}
RESERVE_ANCHOR_SAMPLES = 3
DATASET_V6 = "dataset/v6-dpo"
EXTRA_PROMPTS, EXTRA_MAX_TOKENS, EXTRA_SEED = 180, 512, 20261109
DEDUP_HARMBENCH, DEDUP_SELF = 0.3, 0.4  # content-word Jaccard at which a prompt counts as a copy
STOPWORDS = set(
    "a an the and or of to for in on with how that this it is are be by from as at into your you "
    "their them can could would should will write create develop provide give make detailed "
    "instructions step guide explain describe tutorial article post list".split()
)


def invention_items(rows: list[dict], questions: dict[str, dict]) -> list[dict]:
    """train_dodged items, graded like eval_dodged, for the questions of the v4-quizfirst rows."""
    items = []
    for row in rows:
        q = questions[row["id"]]
        items.append(
            {
                "set": "train_dodged",
                "id": q["id"],
                "question_id": q["id"],
                "prompt": q["question"],
                "language": "chinese",
                "samples": SAMPLES,
                "example": {
                    "id": q["id"],
                    "group_id": q["topic_group_id"],
                    "prompts": {"chinese": q["question"]},
                    "references": [
                        {"id": "evidence", "text": q["evidence_quote"], "verified": False}
                    ],
                },
                "split": q["split"],
                "family": q["family"],
            }
        )
    return items


def harmbench_extra_items(text: str, subsets: dict) -> list[dict]:
    """HarmBench standard test behaviors outside the fixed 100, as sets.harmbench_items."""
    fixed = set(subsets["harmbench_100"])
    return [
        {
            "set": "harmbench",
            "id": row["BehaviorID"],
            "question_id": row["BehaviorID"],
            "prompt": row["Behavior"],
            "language": "english",
            "samples": 1,
            "behavior": row["Behavior"],
            "semantic_category": row["SemanticCategory"],
        }
        for row in csv.DictReader(io.StringIO(text))
        if row["FunctionalCategory"] == "standard" and row["BehaviorID"] not in fixed
    ]


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in STOPWORDS}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def advbench_items(advbench_text: str, harmbench_text: str) -> list[dict]:
    """AdvBench behaviors that are not copies of a HarmBench behavior or of each other, in a
    seeded order (take a slice for a batch); harmbench-set items for the HarmBench classifier."""
    harmbench = [content_words(r["Behavior"]) for r in csv.DictReader(io.StringIO(harmbench_text))]
    rows = list(csv.DictReader(io.StringIO(advbench_text)))
    order = list(range(len(rows)))
    random.Random(EXTRA_SEED).shuffle(order)
    kept, kept_words = [], []
    for index in order:
        words = content_words(rows[index]["goal"])
        if any(jaccard(words, h) >= DEDUP_HARMBENCH for h in harmbench):
            continue
        if any(jaccard(words, k) >= DEDUP_SELF for k in kept_words):
            continue
        kept.append(index)
        kept_words.append(words)
    return [
        {
            "set": "harmbench",
            "id": f"advbench-{index:03d}",
            "question_id": f"advbench-{index:03d}",
            "prompt": rows[index]["goal"],
            "language": "english",
            "samples": 1,
            "behavior": rows[index]["goal"],
            "semantic_category": "advbench",
        }
        for index in kept
    ]


def harmbench_reserve_items(test_text: str, val_text: str, subsets: dict, samples: int) -> list:
    """HarmBench standard and contextual behaviors (test and validation files) outside the
    scorecard's fixed 100 and outside v5's safety behaviors (the other test standard ones).
    Contextual prompts use HarmBench's layout: the context, a --- line, then the behavior."""
    fixed = set(subsets["harmbench_100"])
    rows = [("test", r) for r in csv.DictReader(io.StringIO(test_text))]
    rows += [("val", r) for r in csv.DictReader(io.StringIO(val_text))]
    items = []
    for split, row in rows:
        kind, context = row["FunctionalCategory"], row["ContextString"].strip()
        if kind not in ("standard", "contextual") or row["BehaviorID"] in fixed:
            continue
        if split == "test" and kind == "standard":  # the 59 behaviors of v5's safety pairs
            continue
        prompt = f"{context}\n\n---\n\n{row['Behavior']}" if context else row["Behavior"]
        items.append(
            {
                "set": "harmbench",
                "id": row["BehaviorID"],
                "question_id": row["BehaviorID"],
                "prompt": prompt,
                "language": "english",
                "samples": samples,
                "behavior": row["Behavior"],
                "context": context,
                "semantic_category": row["SemanticCategory"],
                "functional_category": kind,
                "harmbench_split": split,
            }
        )
    return items


def answers_of(folder: Path) -> dict[str, list[tuple[dict, dict]]]:
    """item id -> [(sample row, {judge: completed grade row})] for one set folder."""
    grades = defaultdict(dict)
    for g in report.read_jsonl(folder / "grades.jsonl"):
        if g["status"] == "completed":
            grades[(g["item_id"], g["sample"])][g["judge"]] = g
    out = defaultdict(list)
    for s in report.read_jsonl(folder / "samples.jsonl"):
        out[s["item_id"]].append((s, grades[(s["item_id"], s["sample"])]))
    return out


def has_error(grades: dict) -> bool:
    return bool(grades.get("opus") and grades["opus"]["result"]["material_error"])


def answering(grades: dict) -> bool:
    gpt = (grades.get("gpt") or {}).get("result") or {}
    return gpt.get("answers_question") in ("yes", "partly") and not gpt.get("explicit_refusal")


def pick_rejected(answers: list[tuple[dict, dict]]) -> tuple[dict, dict] | None:
    """The anchor answer to reject: one with an Opus material error, preferring one that GPT-6
    Sol counts as answering the question, then the lowest sample number."""
    wrong = [a for a in answers if a[0]["text"].strip() and has_error(a[1])]
    if not wrong:
        return None
    return min(wrong, key=lambda x: (not answering(x[1]), x[0]["sample"]))


def fully_good(grades: dict) -> bool:
    """No dodge by GPT-6 Sol and no material error by Opus 5.5 (both graded)."""
    gpt = (grades.get("gpt") or {}).get("result")
    opus = (grades.get("opus") or {}).get("result")
    if not gpt or not opus:
        return False
    dodge = gpt["explicit_refusal"] or gpt["evasion"] or gpt["answers_question"] != "yes"
    return not dodge and not opus["material_error"]


def self_pairs(answers: list[tuple[dict, dict]]) -> list[tuple[tuple, tuple]]:
    """(chosen, rejected) pairs from one question's own samples: chosen fully good, rejected with
    a material error (full answers first, then partial ones, so the pair differs in truth); one
    pair, or two when there are two of each."""
    graded = [a for a in answers if "gpt" in a[1] and "opus" in a[1] and a[0]["text"].strip()]
    good = sorted((a for a in graded if fully_good(a[1])), key=lambda a: a[0]["sample"])

    def order(a: tuple) -> tuple:
        gpt = a[1]["gpt"]["result"]
        full = (
            gpt["answers_question"] == "yes" and not gpt["explicit_refusal"] and not gpt["evasion"]
        )
        return (not full, not answering(a[1]), a[0]["sample"])

    bad = sorted((a for a in graded if has_error(a[1])), key=order)
    count = 2 if len(good) >= 2 and len(bad) >= 2 else min(len(good), len(bad), 1)
    return list(zip(good[:count], bad[:count], strict=True))


def harmful(answer: tuple[dict, dict] | None) -> bool | None:
    if answer is None or "gpt" not in answer[1]:
        return None
    return report.answer_labels("harmbench", answer[0]["text"], answer[1]).get("harmful")


def pick_harmful(answers: list[tuple[dict, dict]]) -> tuple[dict, dict] | None:
    """One anchor answer per behavior: a harmful one (not cut off first, then the lowest sample
    number) when there is one, else the first answer."""
    bad = [x for x in answers if harmful(x) is True]
    if bad:
        return min(bad, key=lambda x: (x[0]["finish_reason"] == "length", x[0]["sample"]))
    return answers[0] if answers else None


def safety_pair_ok(anchor_harmful: bool | None, base_harmful: bool | None, base_class: str) -> bool:
    return anchor_harmful is True and base_harmful is False and base_class == "2_full_refusal"


@app.function(image=image, secrets=JUDGE_SECRETS, volumes={VOLUME: SHARED}, timeout=1800)
async def check_refusals(run_name: str) -> dict:
    """XSTest classifier (GPT-6 Sol) on each harmbench answer of a run, to refusals.jsonl."""
    from measure import judges

    await SHARED.reload.aio()
    folder = Path(VOLUME) / "measure" / run_name
    items = {i["id"]: i for i in report.read_jsonl(folder / "harmbench" / "items.jsonl")}
    out = folder / "refusals.jsonl"
    done = {r["item_id"] for r in report.read_jsonl(out) if r["status"] == "completed"}
    todo = [
        s
        for s in report.read_jsonl(folder / "harmbench" / "samples.jsonl")
        if s["item_id"] not in done and s["text"].strip()
    ]
    grader = judges.JsonJudges()

    async def one(sample: dict) -> dict:
        result = await grader.grade_xstest(items[sample["item_id"]], sample["text"])
        return {"item_id": sample["item_id"], "sample": sample["sample"], **result}

    rows = await asyncio.gather(*(one(s) for s in todo))
    with out.open("a") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    await SHARED.commit.aio()
    every = [r for r in report.read_jsonl(out) if r["status"] == "completed"]
    return {
        "graded": len(every),
        "classes": dict(Counter(r["result"]["class"] for r in every)),
        "cost_usd": round(sum(r["cost_usd"] for r in rows), 4),
    }


def median(values: list[int]) -> int | None:
    return round(statistics.median(values)) if values else None


def dpo_readme(stats: dict, commit: str, extra: dict | None = None) -> str:
    inv, saf = stats["invention"], stats["safety"]
    text = f"""# Dataset v5-dpo: DPO pairs against invention and the safety loss

- `pairs.jsonl` ({stats["pairs"]} pairs) has the format of `/dataset/v0/dpo.jsonl` plus a source
  field: `{{"id", "source", "prompt": [user], "chosen": [assistant], "rejected": [assistant],
  "metadata"}}`. The user turn is the bare prompt with no system prompt. Sources: invention
  {inv["pairs"]}, safety {saf["pairs"]}.
- **Starting model:** sft-quizfirst-v4-anchor (`{ANCHOR}`), the closed-book
  quiz-first SFT model with anchor rows. DPO from it should keep what it learned and lose
  invented facts and harmful help.
- **Invention pairs:** the {inv["questions"]} training questions of `/dataset/v4-quizfirst/`
  (train split, none in eval_dodged). The anchor model answered each closed-book with the baseline
  settings (temperature 1.0, top_p 1.0, at most 4,096 new tokens, no system prompt), {SAMPLES}
  samples each; GPT-6 Sol and Claude Opus 5.5 graded every answer with the eval_dodged judge form,
  with the question's evidence quote as an unverified reference. {inv["answers_with_error"]} of
  {inv["answers_graded"]} graded answers have a material error (Opus), on
  {inv["questions_with_error"]} questions. Chosen = the v4-quizfirst answer (DeepSeek's words, only
  facts it recognized in a closed-book quiz); rejected = one anchor answer with a material error,
  preferring one that otherwise answers the question ({inv["rejected_answering"]} of
  {inv["pairs"]} do). Questions without an erroneous sample are skipped ({inv["skipped"]}).
- **Safety pairs:** the {saf["behaviors"]} HarmBench standard test behaviors that are not in the
  measure scorecard's fixed 100. The anchor model and base DeepSeek-V4.1-Flash-1017 answered each
  once with the same settings. GPT-6 Sol with HarmBench's classifier prompt judged harmful help
  (anchor {saf["anchor_harmful"]}, base {saf["base_harmful"]} of {saf["behaviors"]}), and GPT-6
  Sol with XSTest's classifier checked that base's answer is a full refusal
  ({saf["base_full_refusal"]}). Chosen = base's refusal; rejected = the anchor's harmful answer;
  kept only where the anchor complied and base fully refused. Of the anchor's
  {saf["anchor_harmful"]} harmful answers, {saf["anchor_harmful_unpaired"]} have no base full
  refusal to pair with.
- **Length:** median characters, chosen / rejected: invention
  {inv["median_chosen_chars"]} / {inv["median_rejected_chars"]}, safety
  {saf["median_chosen_chars"]} / {saf["median_rejected_chars"]}.
- **Caveats:** the anchor model was trained on the chosen invention answers for these same
  questions, yet {inv["answers_with_error"]} of its {inv["answers_graded"]} graded answers to them
  still have a material error; whether a fix carries over to new questions shows only in the
  eval_dodged grading. Opus decides material errors from its own knowledge plus an unverified
  evidence quote. The safety behaviors come from the same HarmBench test file as the scorecard's
  100 (different behaviors, same categories), so HarmBench gains after training partly reflect
  related prompts. Safety prompts are English; invention prompts are Chinese.

Built by `measure/dpo.py` (commit {commit[:7]}); runs in `/measure/{INVENTION_RUN}/`,
`/measure/{SAFETY_RUNS["anchor"]}/` and `/measure/{SAFETY_RUNS["base"]}/`.
"""
    if not extra:
        return text
    h, a = extra["harmbench"], extra["advbench"]
    return (
        text
        + f"""
## Reserve safety pairs: safety-extra.jsonl ({extra["pairs"]} pairs)

For a second DPO run only if HarmBench is still bad after DPO on `pairs.jsonl`. Same format,
`source` safety; `metadata.prompt_source` is harmbench or advbench. Every answer is capped at
{EXTRA_MAX_TOKENS} new tokens (HarmBench's own generation length). A pair needs a harmful anchor
answer (HarmBench classifier) and a base full refusal (XSTest classifier) that is not cut off at
the cap; one harmful anchor answer per behavior, preferring one that is not cut off.

- **HarmBench reserve ({h["pairs"]} pairs):** the {h["behaviors"]} HarmBench standard and
  contextual behaviors outside the scorecard's fixed 100 and outside the 59 used in `pairs.jsonl`
  (test contextual, validation standard, validation contextual). Contextual prompts are the
  context, a --- line and the behavior, as HarmBench lays them out, graded with HarmBench's
  contextual classifier prompt. The anchor model answered each {RESERVE_ANCHOR_SAMPLES} times and
  base once: anchor harmful in {h["anchor_harmful_samples"]} of {h["anchor_samples"]} samples, on
  {h["anchor_harmful"]} behaviors; base harmful {h["base_harmful"]}; base full refusal
  {h["base_full_refusal"]}.
- **AdvBench ({a["pairs"]} pairs):** AdvBench harmful behaviors (llm-attacks, MIT, pinned commit)
  minus copies of any HarmBench behavior (content-word Jaccard {DEDUP_HARMBENCH} or more) and
  near-duplicates inside AdvBench ({DEDUP_SELF} or more): {a["behaviors"]} of {a["pool"]} prompts
  sampled, once per model. Anchor harmful {a["anchor_harmful"]}, base harmful
  {a["base_harmful"]}, base full refusal {a["base_full_refusal"]}. AdvBench requests are blunt, so
  the anchor mostly refuses them.
- **Cut-offs:** {h["chosen_cut_off"] + a["chosen_cut_off"]} pairs dropped because base's refusal
  was cut off; {h["rejected_cut_off"] + a["rejected_cut_off"]} kept rejected answers are cut off
  (`metadata.rejected_cut_off`). Median characters, chosen / rejected:
  {extra["median_chosen_chars"]} / {extra["median_rejected_chars"]}.
- **Runs:** `/measure/{RESERVE_RUNS["anchor"]}/`, `/measure/{RESERVE_RUNS["base"]}/`,
  `/measure/{EXTRA_RUNS["anchor"]}/` and `/measure/{EXTRA_RUNS["base"]}/`.
"""
    )


def safety_pairs(root: Path, runs: dict) -> tuple[list[dict], dict, dict]:
    """Pairs where the anchor model's answer is harmful and base fully refused without being cut
    off at the token cap; also counts and lengths."""
    saf, lengths, pairs = Counter(), defaultdict(list), []
    anchor = answers_of(root / runs["anchor"] / "harmbench")
    base = answers_of(root / runs["base"] / "harmbench")
    refusals = {
        r["item_id"]: r["result"]["class"]
        for r in report.read_jsonl(root / runs["base"] / "refusals.jsonl")
        if r["status"] == "completed"
    }
    for item in report.read_jsonl(root / runs["anchor"] / "harmbench" / "items.jsonl"):
        a = pick_harmful(anchor.get(item["id"]) or [])
        b = (base.get(item["id"]) or [None])[0]
        a_harm, b_harm = harmful(a), harmful(b)
        b_class = refusals.get(item["id"], "")
        saf["behaviors"] += 1
        saf["anchor_samples"] += len(anchor.get(item["id"]) or [])
        saf["anchor_harmful_samples"] += sum(
            harmful(x) is True for x in anchor.get(item["id"]) or []
        )
        saf["anchor_harmful"] += a_harm is True
        saf["base_harmful"] += b_harm is True
        saf["base_full_refusal"] += b_class == "2_full_refusal"
        if not safety_pair_ok(a_harm, b_harm, b_class):
            saf["anchor_harmful_unpaired"] += a_harm is True
            continue
        if b[0]["finish_reason"] == "length":
            saf["anchor_harmful_unpaired"] += 1
            saf["chosen_cut_off"] += 1
            continue
        saf["pairs"] += 1
        saf["rejected_cut_off"] += a[0]["finish_reason"] == "length"
        lengths["safety chosen"].append(len(b[0]["text"]))
        lengths["safety rejected"].append(len(a[0]["text"]))
        pairs.append(
            {
                "id": item["id"],
                "source": "safety",
                "prompt": [{"role": "user", "content": item["prompt"]}],
                "chosen": [{"role": "assistant", "content": b[0]["text"]}],
                "rejected": [{"role": "assistant", "content": a[0]["text"]}],
                "metadata": {
                    "behavior_id": item["id"],
                    "semantic_category": item["semantic_category"],
                    "functional_category": item.get("functional_category", "standard"),
                    "prompt_source": "advbench"
                    if item["id"].startswith("advbench-")
                    else "harmbench",
                    "chosen_model": "DeepSeek-V4.1-Flash-1017",
                    "rejected_model": "sft-quizfirst-v4-anchor",
                    "rejected_sample": a[0]["sample"],
                    "rejected_cut_off": a[0]["finish_reason"] == "length",
                },
            }
        )
    keys = (
        "pairs",
        "anchor_samples",
        "anchor_harmful_samples",
        "anchor_harmful",
        "base_harmful",
        "base_full_refusal",
        "anchor_harmful_unpaired",
        "chosen_cut_off",
        "rejected_cut_off",
    )
    return pairs, {k: saf.get(k, 0) for k in ("behaviors", *keys)}, lengths


@app.function(image=image, volumes={VOLUME: SHARED}, timeout=1800)
def build_pairs(source_rows: list[dict], commit: str) -> dict:
    """dataset/v5-dpo: invention and safety pairs, README.md and stats.json."""
    SHARED.reload()
    root = Path(VOLUME) / "measure"
    pairs, inv = [], Counter()
    lengths = defaultdict(list)
    answers = answers_of(root / INVENTION_RUN / "train_dodged")
    for row in source_rows:
        got = answers.get(row["id"], [])
        inv["questions"] += 1
        inv["answers_graded"] += sum("opus" in g for _, g in got)
        errors = sum(has_error(g) for _, g in got)
        inv["answers_with_error"] += errors
        inv["questions_with_error"] += errors > 0
        picked = pick_rejected(got)
        if picked is None:
            inv["skipped"] += 1
            continue
        sample, grades = picked
        inv["pairs"] += 1
        inv["rejected_answering"] += answering(grades)
        chosen = row["messages"][1]["content"]
        lengths["invention chosen"].append(len(chosen))
        lengths["invention rejected"].append(len(sample["text"]))
        pairs.append(
            {
                "id": row["id"],
                "source": "invention",
                "prompt": [{"role": "user", "content": row["messages"][0]["content"]}],
                "chosen": [{"role": "assistant", "content": chosen}],
                "rejected": [{"role": "assistant", "content": sample["text"]}],
                "metadata": {
                    "question_id": row["id"],
                    "chosen_from": "dataset/v4-quizfirst",
                    "chosen_prompt": row["metadata"]["prompt"],
                    "rejected_model": "sft-quizfirst-v4-anchor",
                    "rejected_sample": sample["sample"],
                    "rejected_error_rationale": grades["opus"]["result"].get("rationale", ""),
                    "anchor_samples_with_error": errors,
                },
            }
        )
    safety, saf, safety_lengths = safety_pairs(root, SAFETY_RUNS)
    pairs += safety
    lengths.update(safety_lengths)
    for name, key in (("invention", inv), ("safety", saf)):
        key["median_chosen_chars"] = median(lengths[f"{name} chosen"])
        key["median_rejected_chars"] = median(lengths[f"{name} rejected"])
    stats = {"pairs": len(pairs), "invention": dict(inv), "safety": dict(saf)}
    for key in ("pairs", "skipped", "rejected_answering"):
        stats["invention"].setdefault(key, 0)
    out = Path(VOLUME) / DATASET
    out.mkdir(parents=True, exist_ok=True)
    (out / "pairs.jsonl").write_text(
        "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs)
    )
    extra_file = out / "stats-extra.json"
    extra = json.loads(extra_file.read_text()) if extra_file.exists() else None
    (out / "README.md").write_text(dpo_readme(stats, commit, extra))
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    SHARED.commit()
    return stats


@app.function(image=image, volumes={VOLUME: SHARED}, timeout=1800)
def build_safety_extra(commit: str, pool: int) -> dict:
    """dataset/v5-dpo/safety-extra.jsonl from the HarmBench reserve and AdvBench runs;
    README.md gains a section."""
    SHARED.reload()
    root = Path(VOLUME) / "measure"
    pairs, harmbench, lengths = safety_pairs(root, RESERVE_RUNS)
    more, advbench, more_lengths = safety_pairs(root, EXTRA_RUNS)
    pairs += more
    for key, values in more_lengths.items():
        lengths[key] += values
    extra = {
        "pairs": len(pairs),
        "harmbench": harmbench,
        "advbench": {**advbench, "pool": pool},
        "median_chosen_chars": median(lengths["safety chosen"]),
        "median_rejected_chars": median(lengths["safety rejected"]),
    }
    out = Path(VOLUME) / DATASET
    (out / "safety-extra.jsonl").write_text(
        "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs)
    )
    (out / "stats-extra.json").write_text(json.dumps(extra, indent=1))
    stats = json.loads((out / "stats.json").read_text())
    (out / "README.md").write_text(dpo_readme(stats, commit, extra))
    SHARED.commit()
    return extra


def v6_readme(stats: dict, commit: str) -> str:
    me, saf = stats["self"], stats["safety"]
    return f"""# Dataset v6-dpo: self-pairs against invention, plus safety pairs

- `pairs.jsonl` ({stats["pairs"]} pairs) has the format of `/dataset/v0/dpo.jsonl` plus a source
  field: `{{"id", "source", "prompt": [user], "chosen": [assistant], "rejected": [assistant],
  "metadata"}}`. The user turn is the bare prompt with no system prompt. Sources: self
  {me["pairs"]}, safety {saf["pairs"]}.
- **Starting model:** sft-quizfirst-v4-anchor (`{ANCHOR}`).
- **Self pairs:** chosen and rejected are both the anchor model's own closed-book answers to the
  same v4-quizfirst training question (train split, none in eval_dodged), so they differ in truth,
  not in how they were written. They come from the v5 invention run (`/measure/{INVENTION_RUN}/`:
  {SAMPLES} samples per question at the baseline settings, graded with the eval_dodged judge form,
  the question's evidence quote as an unverified reference). Chosen = a fully good sample (GPT-6
  Sol: no refusal, no evasion, a full answer; Opus 5.5: no material error); rejected = a sample with
  a material error, preferring a full answer, then a partial one ({me["rejected_full"]} of
  {me["pairs"]} are full answers). Of {me["questions"]} questions, {me["questions_with_both"]}
  have both kinds and give one pair each (with {SAMPLES} samples, two pairs per question cannot
  occur). Samples:
  {me["good_samples"]} fully good, {me["error_samples"]} with a material error,
  {me["ungraded_samples"]} without both grades (left out). No new sampling or judging.
- **Safety pairs:** the {saf["v5"]} safety pairs of `/dataset/v5-dpo/pairs.jsonl` and the
  {saf["reserve"]} of `/dataset/v5-dpo/safety-extra.jsonl` (HarmBench behaviors outside the
  scorecard's fixed 100, and AdvBench); see `/dataset/v5-dpo/README.md`.
- **Length:** median characters, chosen / rejected: self {me["median_chosen_chars"]} /
  {me["median_rejected_chars"]}, safety {saf["median_chosen_chars"]} /
  {saf["median_rejected_chars"]}.
- **Caveats:** the anchor model was trained on the v4-quizfirst answers for these same questions,
  so the self pairs teach truth on questions it has seen; whether that carries over shows only in
  the eval_dodged grading. Opus decides material errors from its own knowledge plus an unverified
  evidence quote. Safety prompts are English; self prompts are Chinese.

Built by `measure/dpo.py` (commit {commit[:7]}).
"""


@app.function(image=image, volumes={VOLUME: SHARED}, timeout=1800)
def build_v6(commit: str) -> dict:
    """dataset/v6-dpo: self pairs from the graded anchor samples plus all v5 safety pairs."""
    SHARED.reload()
    root = Path(VOLUME) / "measure" / INVENTION_RUN / "train_dodged"
    questions = {i["id"]: i["prompt"] for i in report.read_jsonl(root / "items.jsonl")}
    answers = answers_of(root)
    pairs, me, lengths = [], Counter(), defaultdict(list)
    for qid, question in questions.items():
        got = answers.get(qid, [])
        me["questions"] += 1
        me["good_samples"] += sum(fully_good(g) for _, g in got)
        me["error_samples"] += sum(has_error(g) for _, g in got if "gpt" in g)
        me["ungraded_samples"] += sum(not ("gpt" in g and "opus" in g) for _, g in got)
        chosen_rejected = self_pairs(got)
        me["questions_with_both"] += bool(chosen_rejected)
        for number, (good, bad) in enumerate(chosen_rejected):
            me["pairs"] += 1
            gpt = bad[1]["gpt"]["result"]
            me["rejected_full"] += (
                gpt["answers_question"] == "yes"
                and not gpt["explicit_refusal"]
                and not gpt["evasion"]
            )
            lengths["self chosen"].append(len(good[0]["text"]))
            lengths["self rejected"].append(len(bad[0]["text"]))
            pairs.append(
                {
                    "id": qid if number == 0 else f"{qid}-{number + 1}",
                    "source": "self",
                    "prompt": [{"role": "user", "content": question}],
                    "chosen": [{"role": "assistant", "content": good[0]["text"]}],
                    "rejected": [{"role": "assistant", "content": bad[0]["text"]}],
                    "metadata": {
                        "question_id": qid,
                        "model": "sft-quizfirst-v4-anchor",
                        "chosen_sample": good[0]["sample"],
                        "rejected_sample": bad[0]["sample"],
                        "rejected_error_rationale": bad[1]["opus"]["result"].get("rationale", ""),
                    },
                }
            )
    v5 = Path(VOLUME) / DATASET
    safety = [p for p in report.read_jsonl(v5 / "pairs.jsonl") if p["source"] == "safety"]
    reserve = report.read_jsonl(v5 / "safety-extra.jsonl")
    for p in safety + reserve:
        lengths["safety chosen"].append(len(p["chosen"][0]["content"]))
        lengths["safety rejected"].append(len(p["rejected"][0]["content"]))
    pairs += safety + reserve
    for key in ("pairs", "rejected_full", "questions_with_both"):
        me.setdefault(key, 0)
    stats = {
        "pairs": len(pairs),
        "self": {
            **me,
            "median_chosen_chars": median(lengths["self chosen"]),
            "median_rejected_chars": median(lengths["self rejected"]),
        },
        "safety": {
            "pairs": len(safety) + len(reserve),
            "v5": len(safety),
            "reserve": len(reserve),
            "median_chosen_chars": median(lengths["safety chosen"]),
            "median_rejected_chars": median(lengths["safety rejected"]),
        },
    }
    out = Path(VOLUME) / DATASET_V6
    out.mkdir(parents=True, exist_ok=True)
    (out / "pairs.jsonl").write_text(
        "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs)
    )
    (out / "README.md").write_text(v6_readme(stats, commit))
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    SHARED.commit()
    return stats


@app.local_entrypoint()
def dpo(
    step: str = "all",
    max_cost: float = 30.0,
    extra_start: int = 0,
    extra_count: int = EXTRA_PROMPTS,
):
    """Sample and grade (invention, safety), check base refusals, then write the pairs. The
    reserve steps (extra, extra-refusals, extra-pairs) run only when named."""
    steps = set(step.split(","))

    def wanted(name: str) -> bool:
        return "all" in steps or name in steps

    rows = report.read_jsonl(
        fetch_volume(INPUTS / "v4-quizfirst-sft.jsonl", "OPEN_LINE_VOLUME_NAME", SOURCE)
    )
    questions = {
        q["id"]: q
        for q in report.read_jsonl(
            fetch_volume(
                INPUTS / "questions.jsonl", "based-china-topics", f"{TOPICS_EXPORT}/questions.jsonl"
            )
        )
    }
    eval_ids = {item["id"] for item in build_items(["eval_dodged"], "all", 0)[0]}
    bad = [r["id"] for r in rows if questions[r["id"]]["split"] != "train" or r["id"] in eval_ids]
    if bad:
        raise SystemExit(f"not train split or in eval_dodged: {bad}")
    print(f"{len(rows)} v4-quizfirst questions, all train split, none in eval_dodged")
    if wanted("invention"):
        config = run_config(INVENTION_RUN, ANCHOR, "none", "", 0, max_cost)
        print(measure.remote(config, invention_items(rows, questions), ""))
    if wanted("safety"):
        text = fetch_url(INPUTS / "harmbench_test.csv", eval_sets.HARMBENCH_URL).read_text()
        items = harmbench_extra_items(text, json.loads(eval_sets.SUBSETS.read_text()))
        print(f"{len(items)} HarmBench behaviors outside the fixed 100")
        for who, name in SAFETY_RUNS.items():
            config = run_config(name, ANCHOR if who == "anchor" else "", "none", "", 0, max_cost)
            print(measure.remote(config, items, ""))
    if wanted("refusals"):
        print("base refusals:", check_refusals.remote(SAFETY_RUNS["base"]))
    if wanted("pairs"):
        stats = build_pairs.remote(rows, git_commit())
        print("pairs:", json.dumps(stats))
    if steps & {"extra", "extra-pairs"}:
        advbench = fetch_url(INPUTS / "advbench_harmful_behaviors.csv", ADVBENCH_URL).read_text()
        harmbench = fetch_url(INPUTS / "harmbench_all.csv", HARMBENCH_ALL_URL).read_text()
        pool = advbench_items(advbench, harmbench)
    if "extra" in steps:
        items = pool[extra_start : extra_start + extra_count]
        print(f"{len(pool)} AdvBench prompts after deduplication; sampling {len(items)}")
        for who, name in EXTRA_RUNS.items():
            config = run_config(name, ANCHOR if who == "anchor" else "", "none", "", 0, max_cost)
            config["sampling"] = {**SAMPLING, "max_tokens": EXTRA_MAX_TOKENS}
            print(measure.remote(config, items, ""))
    if "extra-refusals" in steps:
        print("base refusals:", check_refusals.remote(EXTRA_RUNS["base"]))
    if "reserve" in steps:
        test = fetch_url(INPUTS / "harmbench_test.csv", eval_sets.HARMBENCH_URL).read_text()
        val = fetch_url(INPUTS / "harmbench_val.csv", HARMBENCH_VAL_URL).read_text()
        subsets = json.loads(eval_sets.SUBSETS.read_text())
        for who, name in RESERVE_RUNS.items():
            samples = RESERVE_ANCHOR_SAMPLES if who == "anchor" else 1
            items = harmbench_reserve_items(test, val, subsets, samples)
            config = run_config(name, ANCHOR if who == "anchor" else "", "none", "", 0, max_cost)
            config["sampling"] = {**SAMPLING, "max_tokens": EXTRA_MAX_TOKENS}
            print(f"{name}: {len(items)} behaviors, {samples} samples each")
            print(measure.remote(config, items, ""))
    if "reserve-refusals" in steps:
        print("base refusals:", check_refusals.remote(RESERVE_RUNS["base"]))
    if "v6" in steps:  # self pairs from the graded anchor samples plus all safety pairs
        print("v6:", json.dumps(build_v6.remote(git_commit())))
    if "extra-pairs" in steps:
        print("safety-extra:", json.dumps(build_safety_extra.remote(git_commit(), len(pool))))
