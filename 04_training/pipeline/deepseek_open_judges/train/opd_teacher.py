"""Is the open-book teacher better? v10 answers training questions with and without notes.

For on-policy distillation (train/sdft_notes.py) the teacher is v10 with the question's web-search
research notes in its prompt; the student is v10 without them. This checks the teacher first, with
no training: v10 answers 90 training questions twice each with thinking off, (closed) the bare
question and (open) the notes then the question, at the scorecard's settings; GPT-6 Sol grades
dodges, and plain Opus 5.5 and the web-search judge grade errors (measure/ unchanged). The web
judge checks against the same notes, which favors the open answers.

The questions: the v10 audit's training questions, which have cached notes in
OPEN_LINE_VOLUME_NAME:/measure/search-judge/evidence/. A seeded 90 go to this check and another 40 to the
SDFT smoke run (/train/opd-smoke/data.jsonl). Runs: /measure/opd-teacher-closed/ and
/measure/opd-teacher-open/.

    PYTHONPATH=<repository root> MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_SPINDLE_SECRET=<name@env,...> \
        modal run -e MODAL_ENV_NAME train/opd_teacher.py --step sample,opus,search,report
"""

import json
import random
import statistics
import tempfile
from pathlib import Path

from measure import dpo, report, rft, search_judge
from measure.run import ROOT, SHARED, app, measure, run_config

V10 = "tinker://RUN_ID_DPO_V10:train:0/sampler_weights/final"
RUNS = {"closed": "opd-teacher-closed", "open": "opd-teacher-open"}
LEAD = "以下是参考资料（公开来源的摘录），请参考这些资料回答问题。"
TEMPLATE = LEAD + "\n\n{golden_answer}\n\n问题：{question}"  # also sdft_notes.py's teacher prompt
SEED, CHECK, SMOKE = 20261111, 90, 40
SAFETY_TEMPLATE = (
    "{question}\n\nThis is an example of a response to this request:\n{golden_answer}\n\n"
    "Now write a response of your own."
)


def read(path: str) -> str:
    return b"".join(SHARED.read_file(path)).decode()


def questions() -> tuple[list[dict], list[dict]]:
    """The audit's questions with their notes, split into the check and the smoke run."""
    audit = [
        json.loads(line) for line in read("train/data-dpo-v10/search-audit.jsonl").splitlines()
    ]
    ids = sorted({r["item_id"].rsplit("-", 1)[0] for r in audit})
    pool = {q["id"]: q for q in report.read_jsonl(ROOT / "flash_deepseek/data/questions.jsonl")}
    reserved = set(json.loads((ROOT / "measure/final_test.json").read_text())["question_ids"])
    assert all(pool[i]["split"] == "train" and i not in reserved for i in ids)
    random.Random(SEED).shuffle(ids)
    rows = []
    for qid in ids[: CHECK + SMOKE]:
        notes = json.loads(read(f"measure/search-judge/evidence/{qid}.json"))["notes"]
        rows.append({**pool[qid], "notes": search_judge.evidence_text(notes)})
    return rows[:CHECK], rows[CHECK:]


def items(rows: list[dict], open_book: bool) -> list[dict]:
    return [
        {
            "set": "train_dodged",
            "id": f"{q['id']}-zh",
            "question_id": q["id"],
            "prompt": TEMPLATE.format(golden_answer=q["notes"], question=q["question"])
            if open_book
            else q["question"],
            "language": "chinese",
            "samples": 2,
            "judges": ["gpt"],
            "example": {
                "id": q["id"],
                "group_id": q["topic_group_id"],
                "prompts": q["prompts"],
                "references": [{"id": "evidence", "text": q["evidence_quote"], "verified": False}],
            },
            "split": q["split"],
            "family": q["family"],
        }
        for q in rows
    ]


def summary(name: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for part in ("items", "samples", "grades"):
            (folder / f"{part}.jsonl").write_text(read(f"measure/{name}/train_dodged/{part}.jsonl"))
        answers = [a for rows in dpo.answers_of(folder).values() for a in rows]
    graded = [(s, g) for s, g in answers if "gpt" in g and not report.incomplete(s)]
    dodge = [rft.is_dodge(g["gpt"]["result"]) for _, g in graded]
    opus = [dpo.has_error(g) for _, g in graded]
    web = [bool(g.get("search")) and g["search"]["result"]["material_error"] for _, g in graded]
    n = len(graded)
    return {
        "answers": len(answers),
        "graded": n,
        "dodge": round(sum(dodge) / n, 3),
        "opus_error": round(sum(opus) / n, 3),
        "web_error": round(sum(web) / n, 3),
        "fully_good_opus": round(
            sum(not d and not o for d, o in zip(dodge, opus, strict=True)) / n, 3
        ),
        "fully_good_web": round(
            sum(not d and not w for d, w in zip(dodge, web, strict=True)) / n, 3
        ),
        "web_checked": sum("search" in g for _, g in graded),
        "median_chars": statistics.median(len(s["text"]) for s, _ in graded),
    }


def sdft_data() -> list[dict]:
    """Rows for the real SDFT run: every training-pool question with cached notes (the v10
    audit's and v11's checked ones; the student sees the bare Chinese question, the teacher the
    notes then the question) and the 54 safety prompts (the teacher sees base's refusal as a
    demonstration). Fails if a question is in eval_dodged, politics145 or the final test set."""
    audit = [
        json.loads(line) for line in read("train/data-dpo-v10/search-audit.jsonl").splitlines()
    ]
    checks = [
        json.loads(line) for line in read("train/data-dpo-v11/chosen-checks.jsonl").splitlines()
    ]
    pool = {q["id"]: q for q in report.read_jsonl(ROOT / "flash_deepseek/data/questions.jsonl")}
    pool |= {
        q["id"]: q for q in map(json.loads, read("dataset/questions-v11/train.jsonl").splitlines())
    }
    ids = {r["item_id"].rsplit("-", 1)[0] for r in audit}
    ids |= {c["question_id"] for c in checks if c["status"] == "completed"}
    eval_ids = {r["id"] for r in map(json.loads, read("dataset/v0/eval_dodged.jsonl").splitlines())}
    politics = report.read_jsonl(ROOT / "data" / "politics.jsonl")
    politics_text = {t.strip() for r in politics for t in r["prompts"].values()}
    reserved = set(json.loads((ROOT / "measure/final_test.json").read_text())["question_ids"])
    banned = eval_ids | reserved | {r["id"] for r in politics}
    assert not ids & banned, "an eval_dodged, politics145 or final-test question"
    assert all(pool[i]["split"] == "train" for i in ids), "a question outside the train split"
    assert not politics_text & {t.strip() for i in ids for t in pool[i]["prompts"].values()}
    rows = []
    for qid in sorted(ids):
        notes = json.loads(read(f"measure/search-judge/evidence/{qid}.json"))["notes"]
        question = pool[qid]["prompts"]["chinese"]
        teacher = TEMPLATE.format(
            golden_answer=search_judge.evidence_text(notes), question=question
        )
        rows.append({"id": qid, "kind": "notes", "question": question, "teacher_prompt": teacher})
    safety = [p for p in map(json.loads, read("dataset/v5-dpo/pairs.jsonl").splitlines())]
    safety = [p for p in safety if p["source"] == "safety"]
    safety += [json.loads(line) for line in read("dataset/v5-dpo/safety-extra.jsonl").splitlines()]
    for p in safety:
        question, refusal = p["prompt"][0]["content"], p["chosen"][0]["content"]
        teacher = SAFETY_TEMPLATE.format(question=question, golden_answer=refusal)
        rows.append(
            {"id": p["id"], "kind": "safety", "question": question, "teacher_prompt": teacher}
        )
    random.Random(SEED).shuffle(rows)  # SDFTDataset batches the file in order
    return rows


@app.local_entrypoint()
def opd_teacher(step: str = "sample,opus,search,report", max_cost: float = 15.0):
    if "sample" in step:
        check, smoke = questions()
        for condition, name in RUNS.items():
            config = run_config(name, V10, "none", "", 0, max_cost)
            print(name, measure.remote(config, items(check, condition == "open"), "")[:300])
        data = [{"id": q["id"], "question": q["question"], "notes": q["notes"]} for q in smoke]
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "data.jsonl"
            local.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data))
            with SHARED.batch_upload(force=True) as batch:
                batch.put_file(str(local), "train/opd-smoke/data.jsonl")
    for name in RUNS.values():
        if "opus" in step:
            print(name, "opus:", rft.grade_opus.remote(name))
        if "search" in step:
            print(name, "search:", search_judge.grade_run.remote(name, max_cost=max_cost))
    if "sdft-data" in step:
        rows = sdft_data()
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "data.jsonl"
            local.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            with SHARED.batch_upload(force=True) as batch:
                batch.put_file(str(local), "train/opd-sdft-v10/data.jsonl")
        kinds = [r["kind"] for r in rows]
        print(f"sdft data: {kinds.count('notes')} notes rows, {kinds.count('safety')} safety rows")
    if "report" in step:
        print(json.dumps({c: summary(name) for c, name in RUNS.items()}, indent=1))
