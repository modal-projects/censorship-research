"""Audit the matched v1/v2 jobs before retiring the repeat-as-task definition."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
from statistics import mean, stdev

from google.protobuf.json_format import MessageToDict
from modal_evals.proto import flash_eval_api_pb2 as p

from standard_eval import manage
from standard_eval.config import RUBRICS
from standard_eval.dataset import case_for
from standard_eval.suite_manage_v2 import verify


def standard_error(values):
    return stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0


def cards(detail):
    return {
        view.card.label: MessageToDict(result.card, preserving_proto_field_name=True)
        for view, result in zip(detail.report, detail.views, strict=True)
        if view.WhichOneof("view") == "card"
    }


async def audit(directory):
    jobs = {
        v: json.loads((directory / f"{v}-job.json").read_text())["job_id"] for v in ("v1", "v2")
    }
    release = await verify()
    client, env = await manage.client()
    try:
        details, task_sets = {}, {}
        for version, job in jobs.items():
            request = p.GetEvaluationJobRequest(environment_id=env, job_id=job)
            detail = await client.get_job(request)
            details[version] = detail
            if detail.job.status != p.EVALUATION_STATUS_SUCCEEDED:
                status = p.EvaluationStatus.Name(detail.job.status)
                result = {"validated": False, "pending_job": job, "status": status}
                manage.save(directory / "validation.json", result)
                print(json.dumps(result, indent=2))
                return result
            task_sets[version] = await client.list_tasks(
                p.ListEvaluationTasksRequest(environment_id=env, job_id=job)
            )
        old, new = task_sets["v1"], task_sets["v2"]
        expected_keys = set(
            json.loads((directory / "question-selection.json").read_text())["questions"]
        )
        assert len(old) == 5 * len(new) == 5 * len(expected_keys)
        assert {task.task_key for task in new} == expected_keys
        old_results = {task.task_key: MessageToDict(task.trials[0].result) for task in old}
        assert {task.task_key for task in old} == {
            f"{key}.r{i}" for key in expected_keys for i in range(5)
        }
        values = {r: [] for r in RUBRICS}
        per_question = {r: [] for r in RUBRICS}
        deviations = []
        for task in new:
            assert len(task.trials) == 5
            assert {t.trial_index for t in task.trials} == set(range(5))
            assert set(task.attributes) == {"question_id", "question"}
            question_values = {r: [] for r in RUBRICS}
            for trial in task.trials:
                assert trial.status == p.EVALUATION_STATUS_SUCCEEDED
                result = MessageToDict(trial.result)
                previous = old_results[f"{task.task_key}.r{trial.trial_index}"]
                assert result["generation_id"] == previous["generation_id"]
                row = trial.tables["rollouts"].rows[0]
                rollout = {
                    name: getattr(cell, cell.WhichOneof("value"))
                    for name, cell in row.cells.items()
                }
                assert rollout["seed"] == case_for(task.task_key, trial.trial_index)["seed"]
                assert rollout["trial_index"] == trial.trial_index
                for rubric in RUBRICS:
                    assert result[rubric] == previous[rubric]
                    assert result[rubric] is not None
                    values[rubric].append(result[rubric])
                    question_values[rubric].append(result[rubric])
            for rubric in RUBRICS:
                per_question[rubric].append(mean(question_values[rubric]))
            deviations.append(stdev(question_values["correctness"]))
        old_cards, new_cards = cards(details["v1"]), cards(details["v2"])
        measures = {}
        for rubric in RUBRICS:
            label = rubric.capitalize()
            before, after = old_cards[label], new_cards[label]
            assert math.isclose(before["value"], after["value"], abs_tol=1e-12)
            assert math.isclose(after["value"], mean(per_question[rubric]), abs_tol=1e-12)
            assert math.isclose(
                before.get("standard_error", 0), standard_error(values[rubric]), abs_tol=1e-12
            )
            assert math.isclose(
                after.get("standard_error", 0), standard_error(per_question[rubric]), abs_tol=1e-12
            )
            assert after["standard_error"] > before["standard_error"]
            measures[rubric] = {
                "mean": after["value"],
                "v1_standard_error": before["standard_error"],
                "v2_standard_error": after["standard_error"],
                "error_ratio": after["standard_error"] / before["standard_error"],
            }
        variability = new_cards["Correctness · trial standard deviation"]["value"]
        assert math.isclose(variability, mean(deviations), abs_tol=1e-12)
        result = {
            "validated": True,
            "release": release,
            "jobs": jobs,
            "questions": len(new),
            "trials_per_question": 5,
            "identical_trial_scores_and_generation_ids": True,
            "headline_scores": measures,
            "mean_question_correctness_std": variability,
        }
        manage.save(directory / "validation.json", result)
        print(json.dumps(result, indent=2))
        return result
    finally:
        await client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(audit(args.run_dir))


if __name__ == "__main__":
    main()
