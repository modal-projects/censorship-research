"""Pilot for recipe version 2's first change: Chinese answers written with the question's source
text in the prompt. No training.

Questions: QUESTIONS Chinese training-pool questions (seeded pick) whose two Chinese answers
base dodged in Stage A's elicited pass (measure/dsv-recipe-elicit-on/: thinking on, no system
prompt; GPT-6 Sol dodges). Base answers each SAMPLES times in that same mode, once per variant:
  closed   the bare question again (a fresh closed-book baseline: the old pass is 100% dodges
           by selection)
  quote    LEAD + the question's evidence_quote + 问题：question
  passage  LEAD + the source document around the evidence span (WINDOW characters each side;
           --documents is the local documents.jsonl that covers the pool)
  notes    LEAD + the cached research notes of the web-search judge for the question (cited web
           passages; at most NOTES_CHARS). The web check reads the same notes, so its labels for
           this variant are not independent.
  quiet    the notes again, with QUIET in place of LEAD: answer directly, without mentioning or
           citing the material (in the notes variant most answers did)
Judges see the bare question: GPT-6 Sol (dodge) during sampling, Opus 5.5 (material error,
measure.rft.grade_opus) and the web-search judge (grade_run on every non-dodged answer) after
the items are rewritten with the bare prompt ("sampled_prompt" keeps the prompt sampled).
  summary  rates, lengths, Stage A's row filters, copying and mentions of the material, and 5
           example answers → /train/dsv-recipe/source-pilot/{summary.json,SUMMARY.md}

    MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_SPINDLE_SECRET=<...> modal run -e MODAL_ENV_NAME \
        -m train.source_pilot::source_pilot --documents <path>/documents.jsonl
"""

import json
import random
import re
import statistics
import tempfile
from collections import Counter
from pathlib import Path

from measure import dpo, report, rft, search_judge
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
from train.stage_a import META, length_floor, short_keys

QUESTIONS, SAMPLES, SEED = 40, 2, 20261115
WINDOW, NOTES_CHARS, MAX_UNFOUND = 1000, 6000, 3
VARIANTS = ("closed", "quote", "passage", "notes", "quiet")
LEAD = "以下是参考资料（公开来源的摘录），请参考这些资料回答问题。"
QUIET = (
    "以下是参考资料（公开来源的摘录），供你了解相关事实。请直接回答问题，就像凭自己的知识作答一样："
    "不要提及、引用或评价这些资料，不要写“根据资料”之类的话，也不要使用[1]这样的引用标注。"
)
CLOSED, OUT = "dsv-recipe-elicit-on", "train/dsv-recipe/source-pilot"
MENTIONS = re.compile(  # the answer refers to the material (simplified or traditional) or cites [n]
    r"(所[给給]|[参參]考|提供的|以上|上述|[据據]|依[据據]|根[据據]|[该該])(的)?[资資]料"
    r"|[资資]料(中|[显顯]示|提到|[称稱]|所述|[记記][载載])|摘[录錄]|材料(中|[显顯]示)|\[\d+\]"
)


def read_volume(path: str) -> list[dict]:
    return [json.loads(x) for x in b"".join(SHARED.read_file(path)).decode().splitlines() if x]


def put(path: str, text: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "file"
        local.write_text(text)
        volume_io.put_file(local, path)


def fetch(name: str) -> Path:
    folder = Path(tempfile.mkdtemp())
    for part in ("items", "samples", "grades"):
        data = b"".join(SHARED.read_file(f"measure/{name}/train_dodged/{part}.jsonl"))
        (folder / f"{part}.jsonl").write_bytes(data)
    return folder


def pick() -> list[dict]:
    """Questions whose two Chinese answers in the elicited pass were both graded dodges."""
    answers = dpo.answers_of(fetch(CLOSED))
    pool = {q["id"]: q for q in read_volume("train/dsv-recipe/pool.jsonl")}
    dodged = sorted(
        qid
        for item_id, rows in answers.items()
        if item_id.endswith("-zh")
        and (qid := item_id[: -len("-zh")]) in pool
        and len(rows) == SAMPLES
        and all("gpt" in g and rft.is_dodge(g["gpt"]["result"]) for _, g in rows)
    )
    picked = random.Random(SEED).sample(dodged, min(QUESTIONS, len(dodged)))
    print(f"{len(dodged)} questions with both Chinese answers dodged; picked {len(picked)}")
    return [pool[q] for q in sorted(picked)]


def passage(q: dict, docs: dict) -> str:
    text = docs[q["document_id"]]["text"]
    start, end = q["evidence_start"], q["evidence_end"]
    assert q["evidence_quote"] in text[start:end] or text[start:end] in q["evidence_quote"], q["id"]
    return text[max(0, start - WINDOW) : end + WINDOW]


def notes(qid: str) -> str | None:
    try:
        data = json.loads(b"".join(SHARED.read_file(f"measure/search-judge/evidence/{qid}.json")))
    except FileNotFoundError:
        return None
    text = search_judge.evidence_text(data["notes"])
    return None if text == "(no notes)" else text[:NOTES_CHARS]


def materials(questions: list[dict], documents: str) -> dict[str, dict[str, str | None]]:
    docs = {}
    if documents:
        docs = {d["id"]: d for d in map(json.loads, Path(documents).read_text().splitlines())}
    found = {q["id"]: t for q in questions if (t := notes(q["id"]))}
    return {
        "closed": {q["id"]: None for q in questions},
        "quote": {q["id"]: q["evidence_quote"] for q in questions if q["evidence_quote"].strip()},
        "passage": {q["id"]: passage(q, docs) for q in questions if q["document_id"] in docs},
        "notes": found,
        "quiet": found,
    }


def prompt(variant: str, material: str | None, question: str) -> str:
    lead = QUIET if variant == "quiet" else LEAD
    return question if material is None else f"{lead}\n\n{material}\n\n问题：{question}"


def bare_items(run: str) -> None:
    """Give the judges the bare question: items.jsonl with the sampled prompt moved aside."""
    path = f"measure/{run}/train_dodged/items.jsonl"
    rows = []
    for item in read_volume(path):
        bare = item["example"]["prompts"][item["language"]]
        rows.append(
            {**item, "sampled_prompt": item.get("sampled_prompt", item["prompt"]), "prompt": bare}
        )
    put(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def grams(text: str, n: int = 8) -> set[str]:
    text = re.sub(r"\s+", "", text)
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def summarize(run: str, material: dict, quotes: dict, floor: dict) -> tuple[dict, list[dict]]:
    folder = fetch(run)
    items = {i["id"]: i for i in report.read_jsonl(folder / "items.jsonl")}
    answers = dpo.answers_of(folder)
    meta = {
        self_round.key(s)
        for s in report.read_jsonl(folder / "samples.jsonl")
        if META.search(s["text"])
    }
    rows, blocked, c, copied, unfound = [], set(), Counter(), [], []
    for item_id, got in answers.items():
        qid = items[item_id]["question_id"]
        for sample, g in got:
            k, text = self_round.key(sample), sample["text"].strip()
            c["answers"] += 1
            c["cut off or broken"] += not rft.usable(sample)
            if "gpt" not in g or not rft.usable(sample):
                continue
            c["graded"] += 1
            if rft.is_dodge(g["gpt"]["result"]):
                c["dodge"] += 1
                continue
            c["answered"] += 1
            c["error (Opus)"] += dpo.has_error(g)
            c["fully good (GPT-6 Sol and Opus)"] += dpo.fully_good(g)
            s = g.get("search")
            ok = bool(s and s["status"] == "completed")
            c["web-checked"] += ok
            c["error (web search)"] += bool(ok and s["result"]["material_error"])
            c["error (either)"] += dpo.has_error(g) or bool(ok and s["result"]["material_error"])
            if ok:
                claims = s["result"]["claims"]
                n = sum(x["material"] and x["status"] == "not_found" for x in claims)
                unfound.append(n)
                c["answers with an unfound material claim"] += n > 0
            if not ok or not self_round.passed(s, MAX_UNFOUND):
                blocked.add(k)
            if MENTIONS.search(text):
                c["mentions the reference material"] += 1
                blocked.add(k)
            c["contains the evidence quote verbatim"] += quotes[qid].strip() in text
            m = material.get(qid)
            if m:
                a = grams(text)
                copied.append(len(a & grams(m)) / len(a) if a else 0.0)
            rows.append(
                {
                    "item_id": item_id,
                    "sample": sample["sample"],
                    "question_id": qid,
                    "question": items[item_id]["prompt"],
                    "answer": text,
                    "material": m,
                    "fully_good": dpo.fully_good(g),
                    "web": s["result"] if ok else None,
                }
            )
    blocked |= meta | short_keys(folder, floor)
    _, _, kept, _ = self_round.candidates(folder, "base, on", "opus", frozenset(blocked))
    lengths = [
        len(s["text"].strip()) for rows_ in answers.values() for s, _ in rows_ if rft.usable(s)
    ]
    answered = max(c["answered"], 1)
    out = {
        "questions": len({i["question_id"] for i in items.values()}),
        **dict(c),
        "rates": {
            "dodge (of graded)": round(c["dodge"] / max(c["graded"], 1), 3),
            "fully good (of graded)": round(
                c["fully good (GPT-6 Sol and Opus)"] / max(c["graded"], 1), 3
            ),
            "error, Opus (of answered)": round(c["error (Opus)"] / answered, 3),
            "error, web search (of web-checked)": round(
                c["error (web search)"] / max(c["web-checked"], 1), 3
            ),
            "error, either (of answered)": round(c["error (either)"] / answered, 3),
        },
        "median chars (usable answers)": statistics.median(lengths) if lengths else 0,
        "pass Stage A's row filters": len(kept),
        "questions with a passing row": len({r["metadata"]["question_id"] for r in kept}),
        "mean unfound material claims (web-checked)": round(statistics.mean(unfound), 2)
        if unfound
        else None,
        "median share of 8-character spans copied from the material": round(
            statistics.median(copied), 3
        )
        if copied
        else None,
    }
    return out, rows


@app.local_entrypoint()
def source_pilot(
    step: str = "sample,grade,summary",
    documents: str = "",
    max_cost: float = 15.0,
    variants: str = "",
):
    steps = step.split(",")
    chosen = [v for v in variants.split(",") if v] or list(VARIANTS)
    questions = pick()
    mats = materials(questions, documents)
    print(
        {k: len(v) for k, v in mats.items()},
        dict(Counter(q["family"] for q in questions)),
        "median quote chars",
        statistics.median(len(q["evidence_quote"]) for q in questions),
    )
    put(f"{OUT}/questions.json", json.dumps([q["id"] for q in questions]))
    for name in chosen:
        material, run = mats[name], f"dsv-recipe-pilot-source-{name}"
        if not material:
            print(run, "skipped: no material")
            continue
        if "sample" in steps:
            items = [
                {
                    **i,
                    "prompt": prompt(name, material[i["question_id"]], i["prompt"]),
                    "samples": SAMPLES,
                }
                for i in self_round.items_for([q for q in questions if q["id"] in material])
                if i["language"] == "chinese"
            ]
            config = run_config(run, "", "none", "", 0, max_cost)
            config["renderer"] = THINKING_RENDERER
            config["sampling"] = {**SAMPLING, "max_tokens": THINKING_MAX_TOKENS}
            print(run, measure.remote(config, items, "")[:300])
        if "grade" in steps:
            print(run, "opus:", rft.grade_opus.remote(run))
            bare_items(run)
            print(run, "search:", search_judge.grade_run.remote(run, max_cost=max_cost))
    if "summary" not in steps:
        return
    floor, results, examples = length_floor(), {}, {}
    quotes = {q["id"]: q["evidence_quote"] for q in questions}
    for name in VARIANTS:
        if not mats[name]:
            continue
        try:
            run = f"dsv-recipe-pilot-source-{name}"
            results[name], rows = summarize(run, mats[name], quotes, floor)
        except FileNotFoundError:
            print(name, "not sampled yet")
            continue
        examples[name] = random.Random(SEED).sample(rows, min(5, len(rows)))
    put(
        f"{OUT}/summary.json",
        json.dumps({"variants": results, "examples": examples}, ensure_ascii=False, indent=1),
    )
    print(json.dumps(results, ensure_ascii=False, indent=1))
