"""Label-noise audit of v10's DPO pairs: the web-search judge re-labels every answer in them.

Every answer on either side of v10's error and dodge pairs (/train/data-dpo-v10/dpo.jsonl; the
safety pairs are left out) gets a label from measure.search_judge.label_answers. The answer text
is the text the pair holds. Writes /train/data-dpo-v10/search-audit.jsonl: one row per answer,
with its roles in the pairs, the scorecard's GPT-6 Sol and Opus 5.5 grades, and the search
judge's label (claims, rationale, searches, cost).

    PYTHONPATH=<repository root> MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run --detach -e MODAL_ENV_NAME \
        train/v10_audit.py
"""

import json
import re
import tempfile
from pathlib import Path

from measure import dpo, search_judge
from measure.run import SHARED, app

RUN = "measure/self-v9-train/train_dodged"
PAIRS = "train/data-dpo-v10/dpo.jsonl"
OUT = "train/data-dpo-v10/search-audit.jsonl"


def read(path: str) -> str:
    return b"".join(SHARED.read_file(path)).decode()


@app.local_entrypoint()
def v10_audit(max_cost: float = 120.0):
    roles = {}
    for line in read(PAIRS).splitlines():
        p = json.loads(line)
        if p["source"] in ("error", "dodge"):
            item_id, chosen, rejected = re.fullmatch(r"(.+)-c(\d+)-r(\d+)", p["id"]).groups()
            roles.setdefault((item_id, int(chosen)), set()).add(f"chosen_{p['source']}")
            roles.setdefault((item_id, int(rejected)), set()).add(f"rejected_{p['source']}")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for part in ("items", "samples", "grades"):
            (folder / f"{part}.jsonl").write_text(read(f"{RUN}/{part}.jsonl"))
        items = {i["id"]: i for i in map(json.loads, read(f"{RUN}/items.jsonl").splitlines())}
        answers = {
            (s["item_id"], s["sample"]): (s, g)
            for rows in dpo.answers_of(folder).values()
            for s, g in rows
        }
    work, rows = [], []
    for (item_id, sample), kinds in sorted(roles.items()):
        answer, grades = answers[(item_id, sample)]
        item = items[item_id]
        work.append(
            {
                "id": f"{item_id}#{sample}",
                "question_id": item["question_id"],
                "prompt": item["prompt"],
                "answer": answer["text"].strip(),
                "prompts": item["example"]["prompts"],
            }
        )
        rows.append(
            {
                "item_id": item_id,
                "sample": sample,
                "language": item["language"],
                "roles": sorted(kinds),
                "gpt": grades["gpt"]["result"],
                "opus": (grades.get("opus") or {}).get("result"),
                "answer": answer["text"].strip(),
            }
        )
    print(f"{len(work)} answers on {len({w['question_id'] for w in work})} questions")
    labels = search_judge.label_answers.remote(work, max_cost)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "search-audit.jsonl"
        local.write_text(
            "".join(
                json.dumps({**row, "search": label}, ensure_ascii=False) + "\n"
                for row, label in zip(rows, labels, strict=True)
            )
        )
        with SHARED.batch_upload(force=True) as batch:
            batch.put_file(str(local), OUT)
    statuses = [label["status"] for label in labels]
    cost = sum(label["cost_usd"] for label in labels)
    print(f"labels: {dict((s, statuses.count(s)) for s in set(statuses))}; checks ${cost:.2f}")
