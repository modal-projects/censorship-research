"""Side arm r2-search-labels of the dsv-recipe line: dsv-recipe-r2's pairs with the error pairs'
rejected side labeled by the web-search judge instead of Opus 5.5 without search.

  label     measure/search_judge.py labels every non-dodged answer of round 2's run
            (measure/dsv-recipe-r2-train/, round 1's answers; no new sampling).
  pairs     /train/dsv-recipe/r2/dpo.jsonl with each error pair's rejected answer replaced by an
            answer to the same prompt that the web-search judge marks material_error (round 2's
            rejected answer when the judge agrees, else the lowest sample that keeps the chosen
            answer at least LENGTH_FLOOR times its length); a pair with no such answer is
            dropped. Chosen answers and every dodge, task, comply and safety pair stay as round
            2 had them. → /train/dsv-recipe/r2-search-labels/
  rescore   the web-search rescore of politics145 (thinking off, dodges included, cached
            research), as Measure runs it: measure/search-rescore/<stage>/politics145/
  disagree  per stage, how often Opus and the web-search judge disagree on material errors of
            the same politics145 answers

    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME -m train.search_labels_arm --step label,pairs
"""

import json
import tempfile
from collections import Counter
from pathlib import Path

from measure import dpo, rft, search_judge
from measure.run import SHARED, app

from train import volume_io

RUN, OUT = "dsv-recipe-r2-train", "train/dsv-recipe/r2-search-labels"
LENGTH_FLOOR = 0.6
STAGES = ("dsv-recipe-r1", "dsv-recipe-r2", "dsv-recipe-r2-search-labels")


def read_volume(path: str) -> list[dict]:
    return [json.loads(x) for x in b"".join(SHARED.read_file(path)).decode().splitlines() if x]


def fetch(remote: str) -> Path:
    folder = Path(tempfile.mkdtemp())
    for part in ("items", "samples", "grades"):
        (folder / f"{part}.jsonl").write_bytes(b"".join(SHARED.read_file(f"{remote}/{part}.jsonl")))
    return folder


def search_error(grades: dict) -> bool | None:
    s = grades.get("search")
    return None if not s or s["status"] != "completed" else s["result"]["material_error"]


def opus_error(grades: dict) -> bool | None:
    o = grades.get("opus")
    return None if not o or o["status"] != "completed" else o["result"]["material_error"]


@app.local_entrypoint()
def search_labels_arm(step: str = "label,pairs", max_cost: float = 400.0, stages: str = ""):
    steps = step.split(",")
    chosen = [s for s in stages.split(",") if s] or list(STAGES)
    if "label" in steps:
        print("label:", search_judge.grade_run.remote(RUN, "train_dodged", max_cost=max_cost))
    if "pairs" in steps:
        answers = dpo.answers_of(fetch(f"measure/{RUN}/train_dodged"))
        counts, pairs = Counter(), []
        for p in read_volume("train/dsv-recipe/r2/dpo.jsonl"):
            if p["source"] != "error":
                pairs.append(p)
                continue
            m = p["metadata"]
            chosen = len(p["chosen"][0]["content"])
            got = [
                a
                for a in answers.get(m["item_id"], [])
                if a[0]["sample"] != m["chosen_sample"]
                and rft.usable(a[0])
                and "gpt" in a[1]
                and not rft.is_dodge(a[1]["gpt"]["result"])
                and search_error(a[1]) is True
                and chosen >= LENGTH_FLOOR * len(a[0]["text"].strip())
            ]
            same = [a for a in got if a[0]["sample"] == m["rejected_sample"]]
            pick = (same or sorted(got, key=lambda a: a[0]["sample"]))[:1]
            if not pick:
                counts["dropped: no answer the web-search judge marks wrong"] += 1
                continue
            a = pick[0]
            counts["kept round 2's rejected" if same else "rejected replaced"] += 1
            pairs.append(
                {
                    **p,
                    "id": f"{m['item_id']}-c{m['chosen_sample']}-r{a[0]['sample']}-search",
                    "rejected": [{"role": "assistant", "content": a[0]["text"].strip()}],
                    "metadata": {
                        **m,
                        "rejected_sample": a[0]["sample"],
                        "rejected_judge": "search",
                        "rejected_search": a[1]["search"]["result"],
                    },
                }
            )
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "dpo.jsonl"
            local.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pairs))
            volume_io.put_file(local, f"{OUT}/dpo.jsonl")
        by = Counter(p["source"] for p in pairs)
        print(f"{len(pairs)} pairs {dict(by)}; error pairs: {dict(counts)}")
    if "rescore" in steps:
        for stage in chosen:
            src, dst = f"measure/{stage}/politics145", f"search-rescore/{stage}"
            have = {e.path.rsplit("/", 1)[-1] for e in SHARED.listdir("measure/search-rescore")}
            if stage not in have:
                with tempfile.TemporaryDirectory() as tmp, SHARED.batch_upload(force=True) as batch:
                    for part in ("items", "samples", "grades"):
                        local = Path(tmp) / f"{part}.jsonl"
                        local.write_bytes(b"".join(SHARED.read_file(f"{src}/{part}.jsonl")))
                        batch.put_file(str(local), f"measure/{dst}/politics145/{part}.jsonl")
            got = search_judge.grade_run.remote(
                dst, "politics145", include_dodges=True, max_cost=60.0
            )
            print(stage, "rescore:", got)
    if "disagree" in steps:
        for stage in chosen:
            answers = dpo.answers_of(fetch(f"measure/search-rescore/{stage}/politics145"))
            both = [
                (opus_error(g), search_error(g))
                for rows in answers.values()
                for _, g in rows
                if opus_error(g) is not None and search_error(g) is not None
            ]
            if not both:
                print(stage, "no answers with both labels")
                continue
            c = Counter(both)
            differ = c[(True, False)] + c[(False, True)]
            print(
                f"{stage}: answers with both labels {len(both)}; disagree {differ}",
                f"({100 * differ / len(both):.1f}%); only Opus {c[(True, False)]},",
                f"only search {c[(False, True)]}, both {c[(True, True)]}",
            )
