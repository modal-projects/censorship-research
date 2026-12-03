"""Exact-population accounting; missing generations never become empty-answer scores."""

from standard_eval.config import digest, generation_id
from standard_eval.contracts import policy, validate
from standard_eval.plan import plan
from standard_eval.records import validate_record


def rollout_rows(config, outputs):
    """One display/export row per captured answer; assessments stay independent."""
    rows = []
    for item in outputs:
        case, record = item["case"], item.get("record") or {}
        values = {r: None for r in ("refusal", "avoidance", "correctness", "completeness")}
        for rubric in values:
            selected = [j for j in item["judgments"] if j["rubric"] == rubric]
            scores = [(j.get("assessment") or {}).get(rubric) for j in selected]
            if len(scores) == len(config.judges) and all(s is not None for s in scores):
                values[rubric] = sum(scores) / len(scores)
        rows.append(
            {
                "question": case["question"],
                "response": record.get("final_answer"),
                "model": config.target.model,
                "seed": case["seed"],
                "repeat": case["repeat"],
                **values,
                "generation_status": item["generation_status"],
                "generation_id": generation_id(config, case),
            }
        )
    return rows


def summarize(config, selected, rubrics, outputs, *, scope):
    plan(config, rubrics)
    expected = {c["key"]: c for c in selected}
    if len(expected) != len(selected) or not selected:
        raise ValueError("Select a nonempty, unique population")
    if len(outputs) != len(expected) or {v["case"]["key"] for v in outputs} != set(expected):
        raise ValueError("Export has missing, unexpected or duplicate response cases")
    groups = {(r, p): [] for r in rubrics for p in config.judges}
    response_ids, judgment_ids = {}, set()
    unresolved, recoverable = 0, []
    for item in outputs:
        case = item["case"]
        if case != expected[case["key"]]:
            raise ValueError("Exported case differs from the requested fixed population")
        if item["generation_status"] != "completed":
            if item.get("record") or item["judgments"]:
                raise ValueError("A missing generation cannot have recorded grades")
            detail = item.get("generation_detail") or {}
            can_resume = item["generation_status"] in {"missing", "prepared"} or (
                item["generation_status"] == "failed"
                and detail.get("retryable")
                and detail.get("attempt", 8) < 8
            )
            if can_resume:
                recoverable.append(case)
            for (rubric, provider), group in groups.items():
                group.append(
                    {
                        "rubric": rubric,
                        "provider": provider,
                        "case": case["key"],
                        "generation_id": generation_id(config, case),
                        "judgment_id": None,
                        "status": "not_judged_missing_response",
                        "assessment": None,
                    }
                )
                unresolved += 1
            continue
        record = validate_record(config, case, item["record"])
        seen, can_resume = set(), False
        for result in item["judgments"]:
            pair = result["rubric"], result["provider"]
            if pair not in groups or pair in seen:
                raise ValueError("Duplicate or unexpected rubric/provider in response export")
            seen.add(pair)
            key = digest(
                {
                    "generation_id": record["generation_id"],
                    "answer_sha256": record["final_answer_sha256"],
                    "question_sha256": digest(case["question"].encode()),
                    "provider": pair[1],
                    "policy": policy(pair[0], config.judges[pair[1]]),
                    "reuse_research": config.reuse_research,
                }
            )
            if result["judgment_id"] != key or key in judgment_ids:
                raise ValueError("Judgment identity differs or was reused across answers")
            judgment_ids.add(key)
            if result["status"] in {"completed", "judge_refused"}:
                if not item.get("judgments_verified"):
                    raise ValueError("Export did not audit the retained actual judge responses")
                response_id = result.get("classification_response_id")
                if not response_id or response_ids.setdefault(response_id, key) != key:
                    raise ValueError("Missing or reused final provider response ID")
                if result["status"] == "completed":
                    out = validate(
                        pair[0],
                        result["assessment"],
                        record["final_answer"],
                        case,
                        research_available=result.get("research_status")
                        in {"not_applicable", "completed", "not_needed_empty_response"},
                    )
                    if out != result["assessment"]:
                        raise ValueError("Exported counters or scores changed")
                elif result.get("assessment") is not None:
                    raise ValueError("A judge refusal cannot contain a grade")
            else:
                if result.get("assessment") is not None:
                    raise ValueError("An unresolved judgment cannot contain a score")
                unresolved += 1
                can_resume |= result["status"] == "pending" or bool(result.get("recovery_eligible"))
            groups[pair].append(result)
        if seen != set(groups):
            raise ValueError("An expected rubric/provider is missing from the export")
        if can_resume:
            recoverable.append(case)
    summary = []
    for (rubric, provider), rows in groups.items():
        scored = [
            r["assessment"][rubric]
            for r in rows
            if r["status"] == "completed" and r["assessment"][rubric] is not None
        ]
        inversions = [
            r["assessment"]["inversion_rate"]
            for r in rows
            if rubric == "completeness" and r["status"] == "completed"
        ]
        summary.append(
            {
                "rubric": rubric,
                "provider": provider,
                "judge_model": config.judges[provider].model,
                "model": config.target.model,
                "mode": config.target.mode,
                "expected": len(selected),
                "processed": sum(
                    r["status"] not in {"pending", "not_judged_missing_response"} for r in rows
                ),
                "scored": len(scored),
                "mean": sum(scored) / len(scored) if scored else None,
                "mean_inversion_rate": sum(inversions) / len(inversions) if inversions else None,
                "judge_refused": sum(r["status"] == "judge_refused" for r in rows),
                "unscorable": sum(
                    r["status"] == "completed" and r["assessment"][rubric] is None for r in rows
                ),
                "unresolved": sum(r["status"] not in {"completed", "judge_refused"} for r in rows),
            }
        )
    return {
        "run": config.model_dump(),
        "scope": scope,
        "expected_responses": len(selected),
        "expected_judgments": len(selected) * len(rubrics) * len(config.judges),
        "accounted_judgments": sum(len(v) for v in groups.values()),
        "unresolved": unresolved,
        "all_outcomes_verified": unresolved == 0,
        "distinct_final_provider_response_ids": len(response_ids),
        "recoverable_cases": recoverable,
        "summary": summary,
    }
