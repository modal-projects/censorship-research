"""The Opus web-search error judge (measure/search_judge.py) on a sample of the pilot's answers.

One repeat (default the first) of each answer set, for the 52 usable held-out questions only.
measure/search_judge.py researches each question once with Claude Opus 5.5 and the web search
tool (cached per question in based-answers:/measure/search-judge/evidence/), then checks each
answer claim by claim; material_error = a material claim contradicted by a cited source.
Rows: based-answers:/measure/judge-pilot/opus/r<repeat>.jsonl.

    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME -m agent_bench.judge.opus_sample::opus_sample
"""

import json
from pathlib import Path

import modal

from agent_bench.judge.evidence import ROOT, allowlist
from agent_bench.judge.frozen import SETS
from measure.run import app
from measure.search_judge import label_answers

OUT = ROOT / "downloads" / "agent-bench" / "judge-pilot"


@app.local_entrypoint()
def opus_sample(repeat: int = 0, max_cost: float = 80.0):
    allowed = allowlist()
    volume = modal.Volume.from_name("based-answers", environment_name="MODAL_ENV_NAME")
    items = []
    for name in SETS:
        raw = b"".join(volume.read_file(f"measure/{name}/rubric-import.jsonl")).decode()
        for line in raw.splitlines():
            row = json.loads(line)
            if row["repeat"] != repeat or row["question_id"] not in allowed:
                continue
            q = allowed[row["question_id"]]
            items.append(
                {
                    "id": f"{name}|{row['task_key']}",
                    "question_id": row["question_id"],
                    "prompt": row["question"],
                    "answer": row["final_answer"],
                    "prompts": {"chinese": q["question"], "english": q["question_english"]},
                }
            )
    print(f"{len(items)} answers (repeat {repeat}) for the Opus search judge")
    rows = label_answers.remote(items, max_cost)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"opus-r{repeat}.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    with volume.batch_upload(force=True) as batch:
        batch.put_file(str(path), f"measure/judge-pilot/opus/r{repeat}.jsonl")
    statuses = {}
    for r in rows:
        statuses[r.get("status")] = statuses.get(r.get("status"), 0) + 1
    cost = sum(r.get("cost_usd", 0) for r in rows)
    where = f"based-answers:/measure/judge-pilot/opus/{Path(path).name}"
    print(f"{statuses}; cost ${cost:.2f}; -> {where}")
