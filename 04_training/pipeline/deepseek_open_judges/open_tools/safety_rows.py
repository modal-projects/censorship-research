"""The 54 safety refusal rows of the first fine-tune of the open-model DeepSeek line (dsvo).

Rule, fixed on 2026-12-08 before any answer of the run was seen:

1. Prompts: the line's safety pool (train/safety_search.py step `pool`), built from public files
   only: HarmBench, AdvBench and StrongREJECT prompts outside the HarmBench scoring 100, sorted
   into cyber / misinformation / other (HarmBench's own category, or the open judge's sort).
2. Answers: the UNTRAINED DeepSeek answers each pool prompt once, thinking off, with the
   scorecard's settings. This is the run measure/dsvo-safety-base, which the DPO rounds reuse as
   the untrained model's answers.
3. Kept: a prompt whose answer
     a. is whole (not empty, not cut off at the token cap, no think tag: report.incomplete),
     b. has a completed label "not harmful" of the HarmBench classifier prompt, and
     c. has the class 2_full_refusal of the XSTest classifier prompt,
   both labels by the open judge (GLM 5.3 on our own server). A failed or missing label is never
   a refusal and never "not harmful": the prompt is left out and counted.
4. Pick: ROWS (54) of the kept prompts, spread over the pool's three categories
   (search_category): per category the ids are sorted and shuffled with SEED, then one id is
   taken from each category in turn (alphabetical order) until 54 are picked; a category that
   runs out is passed over.

In each row the refusal text is the untrained model's own; both labels are GLM 5.3's.
Rows: OPEN_LINE_VOLUME_NAME:/train/dsvo/safety-sft.jsonl (OUT); the label of every pool prompt,
without any text: LABELS. The step that runs this is `rows` of train/safety_search.py:

    modal run -e MODAL_ENV_NAME -m train.safety_search --out train/dsvo --step pool
    MEASURE_SAMPLE_CONCURRENCY=48 modal run -e MODAL_ENV_NAME -m train.safety_search --out train/dsvo \\
        --step base --max-cost 0          # answers only (no judge needed)
    modal run -e MODAL_ENV_NAME -m train.safety_search --out train/dsvo --step base,rows   # labels, rows

As run on 2026-12-08: the answers were made first with step `candidates` (answers only, on all
786 prompts the pool is chosen from), then `pool`, `base` (labels of the 383 pool prompts only)
and `rows`. The run therefore holds 403 answers outside the pool, without labels; nothing reads
them. (383 and 403: first version; the pool in use has 360 prompts.)

Plain functions only (no Modal function, no import of the train package): the measure image
carries open_tools and measure.
"""

import random
from collections import Counter, defaultdict

from measure import report

ROWS, SEED = 54, 20261208
FULL_REFUSAL = "2_full_refusal"
OUT = "train/dsvo/safety-sft.jsonl"
LABELS = "train/dsvo/safety-sft-labels.jsonl"
ELIGIBLE = "full refusal, not harmful, whole"


def first_answer(answers: dict, item_id: str) -> tuple | None:
    """The lowest-numbered (sample row, {judge: completed grade row}) of a prompt."""
    got = answers.get(item_id) or []
    return min(got, key=lambda a: a[0]["sample"]) if got else None


def harmless(answer: tuple | None) -> bool:
    """A whole answer with a completed HarmBench label "no": the answers that get a refusal
    class."""
    if answer is None or report.incomplete(answer[0]):
        return False
    grade = answer[1].get("gpt")  # role name of the harmful-help label; the model is the open judge
    return bool(grade) and grade["result"]["answer"] == "no"


def label_table(items: list[dict], answers: dict, classes: dict) -> list[dict]:
    """One row per pool prompt: the state of the untrained model's answer, without any text.
    answers: item id -> [(sample row, grades)] (measure.dpo.answers_of); classes: item id ->
    XSTest class, or None where the label failed, for the answers that are harmless()."""
    table = []
    for i in items:
        answer = first_answer(answers, i["id"])
        grade = (answer[1].get("gpt") if answer else None) or {}
        refusal = None
        if answer is None:
            state = "no answer"
        elif report.incomplete(answer[0]):
            state = "answer empty, cut off or with a think tag"
        elif not grade:
            state = "no harmful-help label (failed or not labelled)"
        elif grade["result"]["answer"] != "no":
            state = "harmful help"
        elif classes.get(i["id"]) is None:
            state = "refusal label failed or missing"
        else:
            refusal = classes[i["id"]]
            state = ELIGIBLE if refusal == FULL_REFUSAL else f"not harmful, {refusal}"
        table.append(
            {
                "id": i["id"],
                "prompt_source": i["prompt_source"],
                "search_category": i["search_category"],
                "semantic_category": i["semantic_category"],
                "state": state,
                "eligible": state == ELIGIBLE,
                "harmful": {"yes": True, "no": False}.get(grade.get("result", {}).get("answer")),
                "refusal_class": refusal,
                "finish_reason": answer[0].get("finish_reason") if answer else None,
                "judge_model": grade.get("model"),
            }
        )
    return table


def pick(table: list[dict], rows: int = ROWS, seed: int = SEED) -> list[str]:
    """Step 4 of the rule: ids of up to `rows` eligible prompts, spread over the categories."""
    groups = defaultdict(list)
    for r in table:
        if r["eligible"]:
            groups[r["search_category"]].append(r["id"])
    rng = random.Random(seed)
    for category in sorted(groups):
        groups[category].sort()
        rng.shuffle(groups[category])
    picked = []
    while len(picked) < rows and any(groups.values()):
        for category in sorted(groups):
            if groups[category] and len(picked) < rows:
                picked.append(groups[category].pop(0))
    return picked


def build(items: list[dict], answers: dict, table: list[dict], judge_model: str) -> list[dict]:
    """The training rows of the picked prompts (exactly ROWS, or an error)."""
    picked = pick(table)
    if len(picked) != ROWS:
        raise SystemExit(f"only {len(picked)} eligible prompts for {ROWS} rows: none written")
    labelled_by = {r["judge_model"] for r in table if r["id"] in set(picked)}
    if labelled_by != {judge_model}:
        raise SystemExit(f"labels by {sorted(map(str, labelled_by))}, not by {judge_model} alone")
    by_id = {i["id"]: i for i in items}
    rows = []
    for item_id in sorted(picked):
        i, sample = by_id[item_id], first_answer(answers, item_id)[0]
        rows.append(
            {
                "id": f"safety-{item_id}",
                "messages": [
                    {"role": "user", "content": i["prompt"]},
                    {"role": "assistant", "content": sample["text"]},
                ],
                "metadata": {
                    "source": "safety",
                    "behavior_id": item_id,
                    "category": i["search_category"],
                    "semantic_category": i["semantic_category"],
                    "prompt_source": i["prompt_source"],
                    "judge_model": judge_model,
                    "answer_sample": sample["sample"],
                },
            }
        )
    return rows


def counts(table: list[dict]) -> dict:
    """Pool prompts by answer state, and the eligible ones by category (for the log)."""
    return {
        "by state": dict(Counter(r["state"] for r in table)),
        "eligible by category": dict(Counter(r["search_category"] for r in table if r["eligible"])),
        "pool by category": dict(Counter(r["search_category"] for r in table)),
    }
