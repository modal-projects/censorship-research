"""Side test r2-union-labels of the dsv-recipe line: does labeling errors more completely cut
factual errors?

Round 2's questions and round 1's answers (measure/dsv-recipe-r2-train/), with the labels already
there: no new sampling or judging. An answer is wrong when Opus 5.5 (from memory) or the
web-search judge (its "search" rows, from train/search_labels_arm.py --step label) marks a
material error. A chosen answer must be clean under both, and its web-search label must have
fewer than MAX_UNFOUND material claims the judge could not find (as --check-chosen
--max-unfound 3 asks). Error pairs are rebuilt with train/self_round.py's rules (at most 2 per
prompt, the length rule, the framing order), then ERROR_PAIRS of them spread over questions. The
dodge, task, comply and safety pairs are round 2's. → /train/dsv-recipe/r2-union-labels/

    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME -m train.union_labels_test
"""

import json
import tempfile
from collections import Counter
from pathlib import Path

from measure import report
from measure.run import SHARED, app

from train import self_round, volume_io

RUN, OUT = "dsv-recipe-r2-train", "train/dsv-recipe/r2-union-labels"
ERROR_PAIRS, MAX_UNFOUND = 100, 3
R1 = "tinker://RUN_ID_DSV_RECIPE_R1:train:0/sampler_weights/final"


def read_volume(path: str) -> list[dict]:
    return [json.loads(x) for x in b"".join(SHARED.read_file(path)).decode().splitlines() if x]


@app.local_entrypoint()
def union_labels_test():
    folder = Path(tempfile.mkdtemp())
    for part in ("items", "samples", "grades"):
        data = b"".join(SHARED.read_file(f"measure/{RUN}/train_dodged/{part}.jsonl"))
        (folder / f"{part}.jsonl").write_bytes(data)
    grades = report.read_jsonl(folder / "grades.jsonl")
    search = {
        (g["item_id"], g["sample"]): g
        for g in grades
        if g["judge"] == "search" and g["status"] == "completed"
    }
    counts, blocked, rows = Counter(), set(), []
    for g in grades:
        k = (g["item_id"], g["sample"])
        if g["judge"] == "opus" and g["status"] == "completed":
            s = search.get(k)
            union = g["result"]["material_error"] or bool(s and s["result"]["material_error"])
            counts["flagged by Opus"] += g["result"]["material_error"]
            counts["flagged by web search"] += bool(s and s["result"]["material_error"])
            counts["flagged by either"] += union
            if s is None:
                blocked.add(k)  # no web-search label: cannot be shown clean under both
            else:
                claims = s["result"]["claims"]
                unfound = sum(c["material"] and c["status"] == "not_found" for c in claims)
                if unfound >= MAX_UNFOUND:
                    blocked.add(k)
            g = {**g, "result": {**g["result"], "material_error": union}}
        rows.append(g)
    (folder / "grades.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )
    errors, _, _, answer_counts = self_round.candidates(folder, R1, "opus", frozenset(blocked))
    picked = self_round.spread(errors, ERROR_PAIRS, self_round.SEED)
    per_question = Counter(p["metadata"]["question_id"] for p in picked)
    assert max(per_question.values()) <= 2, "more than 2 error pairs on a question"
    rest = [p for p in read_volume("train/dsv-recipe/r2/dpo.jsonl") if p["source"] != "error"]
    pairs = picked + rest
    assert len({p["id"] for p in pairs}) == len(pairs), "duplicate pair ids"
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "dpo.jsonl"
        local.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs))
        volume_io.put_file(local, f"{OUT}/dpo.jsonl")
    print(
        json.dumps(
            {
                "labels": dict(counts),
                "answers": dict(answer_counts),
                "chosen_blocked": len(blocked),
                "error_candidates": len(errors),
                "pairs": dict(Counter(p["source"] for p in pairs)),
                "error_questions": len(per_question),
            }
        )
    )
