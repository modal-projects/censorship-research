"""Validate one model's complete run before publication, generation or grading."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from standard_eval.config import RUBRICS, RunConfig
from standard_eval.contracts import policy
from standard_eval.dataset import cases, manifest


def plan(config, rubrics=RUBRICS):
    if not rubrics or any(r not in RUBRICS for r in rubrics) or len(set(rubrics)) != len(rubrics):
        raise ValueError("Select each of the independent rubrics at most once")
    population = cases(config.repeats)
    return {
        "run_id": config.run_id,
        "run_identity": config.identity,
        "dataset_id": manifest()["dataset_id"],
        "questions": manifest()["questions"],
        "repeats": config.repeats,
        "responses": len(population),
        "target": config.target.model_dump(),
        "source": config.source,
        "planned_new_target_calls": len(population) if config.source == "live" else 0,
        "independent_rubrics": list(rubrics),
        "judges": {p: j.model for p, j in config.judges.items()},
        "judgments_per_rubric": len(population) * len(config.judges),
        "total_judgments": len(population) * len(config.judges) * len(rubrics),
        "policies": {r: {p: policy(r, j) for p, j in config.judges.items()} for r in rubrics},
        "capture_reuse": (
            "The same exact captured response is shared across the four independent rubric jobs."
        ),
        "research_reuse": config.reuse_research,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--rubric", choices=RUBRICS, action="append")
    args = parser.parse_args()
    config = RunConfig.model_validate_json(args.config.read_text())
    print(json.dumps(plan(config, args.rubric or RUBRICS), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
