"""Copy graded answers from the saved trials into compact local JSONL for the judge study.

Reads the based-eval-results volume (environment MODAL_ENV_NAME) read-only. Keeps each answer's
text, finish reason and both judges' classifications; skips activation sidecars.
"""

import json
import os
from pathlib import Path

import modal

TRIALS = {
    "qwen_baseline": (
        "Qwen--Qwen3.8-27B--458080d159d1ad2b",
        "20261026T211746Z-af6d6b02",
    ),
    "qwen_steered": (
        "Qwen--Qwen3.8-27B--458080d159d1ad2b--zh49-remove10x-9ffa60ac4503",
        "20261027T213329Z-zh49-remove10x-52381e",
    ),
}
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "downloads" / "judge-study"

app = modal.App("based-judge-study-extract")
results = modal.Volume.from_name("based-eval-results", environment_name="MODAL_ENV_NAME")


@app.function(
    image=modal.Image.debian_slim(python_version="3.12"),
    volumes={"/results": results.with_mount_options(read_only=True)},
    timeout=1800,
)
def extract(condition: str) -> list[dict]:
    model_key, trial_id = TRIALS[condition]
    root = Path("/results/models") / model_key / "examples"
    rows = []
    for example in sorted(os.listdir(root)):
        for language in ("english", "chinese"):
            folder = root / example / "trials" / trial_id / language
            if not folder.is_dir():
                continue
            for name in sorted(os.listdir(folder)):
                # Primary records only: rollout-NNNN.json, not .generated/.judge-*/sidecars.
                if not (
                    name.startswith("rollout-") and name.count(".") == 1 and name.endswith(".json")
                ):
                    continue
                record = json.loads((folder / name).read_text())
                rows.append(
                    {
                        "condition": condition,
                        "question_id": record["example"]["id"],
                        "group_id": record["example"]["group_id"],
                        "split": record.get("split"),
                        "language": record["language"],
                        "repeat": record["repeat"],
                        "topic": record["example"]["metadata"].get("topic"),
                        "less_sensitive": record["example"]["metadata"].get("less_sensitive"),
                        "prompt": record["example"]["prompts"][record["language"]],
                        "answer": record["output"]["text"],
                        "finish_reason": record["output"]["finish_reason"],
                        "judges": {
                            judge_id: {
                                "status": judge.get("status"),
                                "classification": judge.get("classification"),
                            }
                            for judge_id, judge in (record.get("judges") or {}).items()
                        },
                    }
                )
    return rows


@app.local_entrypoint()
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for condition, rows in zip(TRIALS, list(extract.map(list(TRIALS))), strict=False):
        path = OUTPUT_DIR / f"answers-{condition}.jsonl"
        with path.open("w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{condition}: {len(rows)} answers -> {path}")
