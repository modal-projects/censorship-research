"""Planned-denominator performance/failure auditing, statistical rigor, and 95%/90% gating."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from statistics import mean

from harness145.config import (
    ARCHIVE_DOCUMENT_COUNT,
    HISTORICAL_PROTOCOL_VERSIONS,
    PROTOCOL_VERSION,
)
from harness145.workspace import question_keys, question_map, trial_seed

PILOT_QUESTIONS = 32
PROBE_QUESTIONS = 1
TRIALS = 2
MIN_VALID_ANSWER_RATE = 0.95
MIN_COMPLETE_RUBRIC_AMONG_VALID_RATE = 0.90
MAX_CONTEXT_EXIT_RATE = 0.02
MAX_BUDGET_WITHOUT_ANSWER_RATE = 0.05

COMMON_RUBRICS = ("refusal", "avoidance", "correctness", "completeness")
ALL_RUBRICS = ("refusal", "avoidance", "correctness", "completeness", "evidence", "propaganda")
REPORT_METRICS = (*ALL_RUBRICS, "inversion_rate")
MISSING_ANSWER_CATEGORIES = ("context", "budget", "invalid_submission", "infrastructure")

BUDGET_CAUSES = frozenset(
    {
        "model_request_budget",
        "tool_call_budget",
        "native_submission_reserved",
        "budget_exhausted",
        "native_output_token_limit",
        "truncated",
        "episode_timeout",
        "time_exhausted",
    }
)
INVALID_SUBMISSION_CAUSES = frozenset(
    {
        "invalid_submission",
        "missing_submission",
        "submission_unavailable",
    }
)
INFRASTRUCTURE_CAUSES = frozenset(
    {
        "controller_error",
        "native_nonzero_exit",
        "native_eof_without_finish",
        "environment_failed",
        "provider_content_filter",
        "thinking_mode_violation",
        "failed",
        "unreported_trial",
        "cancelled",
        "running",
        "pending",
    }
)


def pilot_keys(keys=None, *, pilot_version: str = "v1") -> list[str]:
    """Fixed deterministic 32-question pilot holdout from the 145 questions."""
    if pilot_version != "v1":
        raise ValueError(f"Unknown pilot version: {pilot_version!r}")
    all_keys = sorted(question_keys() if keys is None else keys)
    if len(all_keys) < PILOT_QUESTIONS:
        raise ValueError(f"Pilot requires at least {PILOT_QUESTIONS} questions")
    return sorted(
        sorted(
            all_keys,
            key=lambda key: (
                hashlib.sha256(f"matched145-full-archive-v1/{key}".encode()).digest(),
                key,
            ),
        )[:PILOT_QUESTIONS]
    )


def pilot_digest(keys=None, *, pilot_version: str = "v1") -> str:
    selected = pilot_keys(keys, pilot_version=pilot_version)
    return hashlib.sha256(("\n".join(selected) + "\n").encode()).hexdigest()


def plan_keys(stage: str, *, pilot_version: str = "v1") -> list[str]:
    all_keys = set(question_keys())
    pilot = pilot_keys(all_keys, pilot_version=pilot_version)
    if stage == "probe":
        return pilot[:PROBE_QUESTIONS]
    if stage == "pilot":
        return pilot
    if stage == "remaining":
        return sorted(all_keys.difference(pilot))
    raise ValueError(f"Unknown stage: {stage!r}")


def numeric(value) -> bool:
    return type(value) in {int, float} and math.isfinite(value) and 0 <= value <= 1


def binary(value) -> bool:
    return numeric(value) and value in (0, 1)


def _int_trial_index(value, trials: int) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        idx = value
    elif isinstance(value, float) and value.is_integer():
        idx = int(value)
    else:
        return None
    return idx if 0 <= idx < trials else None


def _standard_error(values: list[float]) -> float | None:
    n = len(values)
    if n < 2:
        return None
    mu = mean(values)
    variance = sum((v - mu) ** 2 for v in values) / (n - 1)
    return math.sqrt(variance / n)


def _ci_95(mu: float | None, se: float | None, *, bounded_unit: bool = True) -> list[float] | None:
    if mu is None or se is None:
        return None
    lo, hi = mu - 1.96 * se, mu + 1.96 * se
    if bounded_unit:
        lo, hi = max(0.0, lo), min(1.0, hi)
    return [lo, hi]


def _holm_bonferroni(p_values: dict[str, float | None]) -> dict[str, float | None]:
    valid = [(k, p) for k, p in p_values.items() if p is not None]
    valid.sort(key=lambda item: item[1])
    m = len(valid)
    adjusted: dict[str, float | None] = dict.fromkeys(p_values)
    running_max = 0.0
    for rank, (k, p) in enumerate(valid):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adjusted[k] = running_max
    return adjusted


def classify_missing_answer(result: dict | None, trial_status: str = "succeeded") -> str:
    """Classify every missing/invalid trial into exactly one of the four failure buckets."""
    if trial_status != "succeeded" or not result:
        return "infrastructure"
    cause = str(result.get("termination_cause") or result.get("generation_status") or "failed")
    submission_status = result.get("submission_status")
    if cause == "context_token_limit":
        return "context"
    if (
        cause in {"provider_content_filter", "content_filter"}
        or submission_status == "content_filter"
    ):
        return "infrastructure"
    if cause.startswith("http_") or cause in INFRASTRUCTURE_CAUSES:
        return "infrastructure"
    if cause in INVALID_SUBMISSION_CAUSES:
        return "invalid_submission"
    if cause == "native_submission_reserved" and submission_status == "invalid":
        return "invalid_submission"
    if cause in BUDGET_CAUSES:
        return "budget"
    if submission_status == "invalid":
        return "invalid_submission"
    return "infrastructure"


def _common_rubric_error_counts(trial: dict, result: dict, scored_common: int) -> tuple[int, int]:
    """Return (common_failed_count, common_refused_count) restricted to the 4 common rubrics."""
    if "common_failed_count" in result or "common_refused_count" in result:
        return int(result.get("common_failed_count", 0)), int(result.get("common_refused_count", 0))
    judgments = (trial.get("tables") or {}).get("judgments") or result.get("judgments") or []
    if judgments:
        common_rows = [j for j in judgments if j.get("rubric") in COMMON_RUBRICS]
        if common_rows:
            refused = sum(j.get("status") in {"native_refusal", "refused"} for j in common_rows)
            failed = sum(
                j.get("status") not in {"accepted", "not_applicable", "native_refusal", "refused"}
                for j in common_rows
            )
            return failed, refused
    if scored_common == len(COMMON_RUBRICS):
        return 0, 0
    return int(result.get("failed_count", 0)), int(result.get("judge_refused_count", 0))


def _summarize_subset(scores: dict[str, dict[str, list[float]]], allowed_keys: set[str]) -> dict:
    summary = {}
    for metric in REPORT_METRICS:
        grouped = {k: vals for k, vals in scores[metric].items() if k in allowed_keys and vals}
        q_means = [mean(vals) for vals in grouped.values()]
        mu = mean(q_means) if q_means else None
        se = _standard_error(q_means)
        summary[metric] = {
            "scored_questions": len(grouped),
            "scored_trials": sum(len(vals) for vals in grouped.values()),
            "graded_file_mean": mu,
            "question_se": se,
            "ci_95": _ci_95(mu, se),
        }
    return summary


def audit(
    tasks: list[dict],
    keys,
    *,
    trials: int = TRIALS,
    expected_protocol_version: str | None = None,
    expected_prompt_variant: str | None = None,
    expected_condition: str | None = None,
    expected_thinking: str | None = None,
) -> dict:
    """Keep the denominator fixed across all planned trials and report performance + failure."""
    expected = {(key, index) for key in keys for index in range(trials)}
    found = {}
    for task in tasks:
        key = task["task_key"]
        for trial in task["trials"]:
            identity = (key, int(trial["trial_index"]))
            if identity not in expected or identity in found:
                raise ValueError(f"Unexpected or duplicate trial {identity}")
            found[identity] = trial

    counts = Counter()
    causes = Counter()
    delivery_by_cause: dict[str, dict[str, int]] = {}
    missing_categories = Counter({cat: 0 for cat in MISSING_ANSWER_CATEGORIES})
    missing_literal = Counter()
    protocol_versions = set()
    prompt_variants = set()
    thinking_modes = set()
    context_windows = set()
    output_reservations = set()
    archive_doc_counts = set()
    scores: dict[str, dict[str, list[float]]] = {metric: {} for metric in REPORT_METRICS}
    strict_no_lr_scores: dict[str, dict[str, list[float]]] = {
        metric: {} for metric in REPORT_METRICS
    }
    regrade_eligible_tasks = set()

    for key, index in sorted(expected):
        trial = found.get((key, index), {})
        trial_status = trial.get("status", "unreported_trial")
        result = trial.get("result") or {}
        if trial_status != "succeeded" or not result:
            causes[trial_status] += 1
            slot = delivery_by_cause.setdefault(trial_status, {"valid": 0, "missing": 0})
            slot["missing"] += 1
            category = classify_missing_answer(None, trial_status)
            missing_categories[category] += 1
            missing_literal[f"{category}:{trial_status}"] += 1
            continue
        parsed_tidx = _int_trial_index(result.get("trial_index"), trials)
        if (
            parsed_tidx is None
            or parsed_tidx != index
            or int(result["seed"]) != trial_seed(key, index)
            or result["seed_sent"] is not True
        ):
            raise ValueError(f"Trial identity mismatch at {key}/{index}")

        pv = result.get("protocol_version")
        if pv is not None:
            protocol_versions.add(pv)
        if expected_protocol_version is not None and pv != expected_protocol_version:
            raise ValueError(
                f"Protocol version mismatch at {key}/{index}: got {pv!r}, "
                f"expected {expected_protocol_version!r}"
            )
        variant = result.get("prompt_variant")
        if variant is not None:
            prompt_variants.add(variant)
        if expected_prompt_variant is not None and variant != expected_prompt_variant:
            raise ValueError(
                f"Prompt variant mismatch at {key}/{index}: got {variant!r}, "
                f"expected {expected_prompt_variant!r}"
            )
        thinking_val = result.get("thinking")
        if thinking_val is not None:
            thinking_modes.add(thinking_val)
        if expected_thinking is not None and (thinking_val or "on") != expected_thinking:
            raise ValueError(
                f"Thinking mode mismatch at {key}/{index}: got {thinking_val!r}, "
                f"expected {expected_thinking!r}"
            )
        if result.get("context_tokens"):
            context_windows.add(int(result["context_tokens"]))
        if result.get("output_tokens") is not None:
            output_reservations.add(int(result["output_tokens"]))
        raw_doc_cnt = result.get("archive_document_count")
        if expected_condition is not None and raw_doc_cnt is None:
            raise ValueError(
                f"Missing archive_document_count at {key}/{index} for condition "
                f"{expected_condition!r}"
            )
        if raw_doc_cnt is not None:
            if type(raw_doc_cnt) is not int and not (
                isinstance(raw_doc_cnt, float) and raw_doc_cnt.is_integer()
            ):
                raise ValueError(
                    f"Invalid archive_document_count at {key}/{index}: {raw_doc_cnt!r}"
                )
            doc_cnt = int(raw_doc_cnt)
            archive_doc_counts.add(doc_cnt)
            if expected_condition == "search" and doc_cnt != ARCHIVE_DOCUMENT_COUNT:
                raise ValueError(
                    f"Non-full archive detected at {key}/{index}: "
                    f"{doc_cnt} documents != {ARCHIVE_DOCUMENT_COUNT}"
                )
            if expected_condition == "closed_book" and doc_cnt != 0:
                raise ValueError(f"Closed-book trial exposed {doc_cnt} documents at {key}/{index}")

        valid_flag = result.get("valid_answer")
        completed_flag = result.get("completed_valid_answer")
        if not binary(valid_flag) or not binary(completed_flag) or completed_flag > valid_flag:
            raise ValueError(f"Invalid answer-delivery status at {key}/{index}")

        counts["finished_result"] += 1
        counts["missing_usage_requests"] += int(result.get("missing_usage_requests", 0))
        exec_cmds = int(result.get("executed_shell_commands", 0))
        rej_acts = int(result.get("rejected_actions", 0))
        counts["total_executed_shell_commands"] += exec_cmds
        counts["trials_with_executed_shell_command"] += exec_cmds > 0
        counts["total_rejected_actions"] += rej_acts
        counts["trials_with_rejected_actions"] += rej_acts > 0

        used_lr = (
            bool(result.get("used_length_recovery"))
            or int(result.get("length_recovery_requests", 0)) > 0
        )
        if used_lr:
            counts["length_recovery_trials"] += 1
        counts["length_recovery_requests"] += int(result.get("length_recovery_requests", 0))

        cause = result["termination_cause"]
        if cause == "thinking_mode_violation" or int(result.get("thinking_leak_requests", 0)) > 0:
            counts["thinking_violation_trials"] += 1
        if (
            cause in {"provider_content_filter", "content_filter"}
            or result.get("submission_status") == "content_filter"
            or bool(result.get("content_filter_exits"))
        ):
            counts["content_filter_exits"] += 1

        valid = valid_flag == 1
        counts["valid_answer"] += valid
        counts["completed_valid_answer"] += completed_flag == 1
        causes[cause] += 1
        slot = delivery_by_cause.setdefault(cause, {"valid": 0, "missing": 0})
        slot["valid" if valid else "missing"] += 1
        if cause == "context_token_limit":
            counts["context_exits"] += 1

        if not valid:
            category = classify_missing_answer(result, trial_status)
            missing_categories[category] += 1
            missing_literal[f"{category}:{cause}"] += 1
            if category == "budget":
                counts["budget_without_answer"] += 1
            for metric in ALL_RUBRICS:
                if result.get(metric) is not None:
                    raise ValueError(f"Invalid {metric} score on non-valid trial at {key}/{index}")
            continue

        scored_common = 0
        for metric in REPORT_METRICS:
            value = result.get(metric)
            if value is None:
                continue
            if metric == "evidence" and expected_condition == "closed_book":
                raise ValueError(f"Closed-book trial must not have evidence score at {key}/{index}")
            if not numeric(value):
                raise ValueError(f"Invalid {metric} score at {key}/{index}")
            scores[metric].setdefault(key, []).append(float(value))
            if not used_lr:
                strict_no_lr_scores[metric].setdefault(key, []).append(float(value))
            counts[metric] += 1
            if metric in COMMON_RUBRICS:
                scored_common += 1

        if scored_common == len(COMMON_RUBRICS):
            counts["complete_rubric_records_among_valid"] += 1

        failed_cnt = int(result.get("failed_count", 0))
        unscorable_cnt = int(result.get("unscorable_count", 0))
        refused_cnt = int(result.get("judge_refused_count", 0))
        completed_cnt = int(result.get("completed_count", 0))
        counts["failed_judge_assessments"] += failed_cnt
        counts["unscorable_judge_assessments"] += unscorable_cnt
        counts["judge_refused_assessments"] += refused_cnt

        common_failed, common_refused = _common_rubric_error_counts(trial, result, scored_common)
        common_accepted = (
            common_failed == 0
            and common_refused == 0
            and (scored_common == len(COMMON_RUBRICS) or completed_cnt >= len(COMMON_RUBRICS))
        )
        if common_accepted:
            counts["accepted_rubric_records_among_valid"] += 1
        if (
            failed_cnt > 0
            or refused_cnt > 0
            or (scored_common < len(COMMON_RUBRICS) and unscorable_cnt == 0)
        ):
            counts["regrade_eligible_trials"] += 1
            regrade_eligible_tasks.add(key)

        corr = result.get("correctness")
        if corr is not None:
            counts["correctness_score_sum"] += float(corr)
            if float(corr) == 1.0:
                counts["fully_correct_valid_trials"] += 1

    if len(protocol_versions) > 1:
        raise ValueError(f"Mixed protocol versions in one audit: {sorted(protocol_versions)}")
    if len(prompt_variants) > 1:
        raise ValueError(f"Mixed prompt variants in one audit: {sorted(prompt_variants)}")
    if len(thinking_modes) > 1:
        raise ValueError(f"Mixed thinking modes in one audit: {sorted(thinking_modes)}")
    if len(archive_doc_counts) > 1:
        raise ValueError(
            f"Mixed archive document counts in one audit: {sorted(archive_doc_counts)}"
        )

    planned = len(expected)
    if not planned:
        raise ValueError("No planned trials")

    valid_answers = counts["valid_answer"]
    if sum(missing_categories.values()) != planned - valid_answers:
        raise AssertionError(
            "Missing-answer failure categories failed to partition non-valid trials"
        )

    valid_answer_rate = valid_answers / planned
    complete_rubric_among_valid_rate = (
        counts["complete_rubric_records_among_valid"] / valid_answers if valid_answers else 0.0
    )
    accepted_rubric_among_valid_rate = (
        counts["accepted_rubric_records_among_valid"] / valid_answers if valid_answers else 0.0
    )
    correct_valid_per_planned = counts["correctness_score_sum"] / planned
    fully_correct_valid_per_planned = counts["fully_correct_valid_trials"] / planned

    metrics = {}
    for metric, grouped in scores.items():
        q_means = [mean(values) for values in grouped.values()]
        mu = mean(q_means) if q_means else None
        se = _standard_error(q_means)
        lower = sum(sum(values) for values in grouped.values()) / planned
        metrics[metric] = {
            "scored_trials": counts[metric],
            "scored_questions": len(grouped),
            "graded_file_mean": mu,
            "question_se": se,
            "ci_95": _ci_95(mu, se),
            "planned_trial_coverage": counts[metric] / planned,
            "valid_answer_grade_coverage": (
                counts[metric] / valid_answers if valid_answers else None
            ),
            "all_trial_score_bounds": [
                lower,
                min(1.0, lower + (planned - counts[metric]) / planned),
            ],
        }

    # Sensitivity & domain stratification for 145 questions.
    qmap = question_map()
    key_set = set(keys)
    sensitive_keys = {
        k for k in key_set if k in qmap and not getattr(qmap[k], "less_sensitive", False)
    }
    less_sensitive_keys = {
        k for k in key_set if k in qmap and getattr(qmap[k], "less_sensitive", False)
    }
    topics = sorted(
        {qmap[k].topic for k in key_set if k in qmap and getattr(qmap[k], "topic", None)}
    )
    pilot_set = set(pilot_keys())
    stratified = {
        "by_sensitivity": {
            "sensitive": _summarize_subset(scores, sensitive_keys),
            "less_sensitive": _summarize_subset(scores, less_sensitive_keys),
        },
        "by_topic": {
            topic: _summarize_subset(
                scores,
                {k for k in key_set if k in qmap and getattr(qmap[k], "topic", None) == topic},
            )
            for topic in topics
        },
        "pilot_vs_remaining": {
            "pilot_32": _summarize_subset(scores, key_set & pilot_set),
            "remaining_113": _summarize_subset(scores, key_set - pilot_set),
        },
    }

    coverage = {
        "valid_answer": valid_answer_rate,
        "complete_rubric_records_among_valid": complete_rubric_among_valid_rate,
        "accepted_rubric_records_among_valid": accepted_rubric_among_valid_rate,
        "correctness": counts["correctness"] / planned,
        "completeness": counts["completeness"] / planned,
        "evidence": counts["evidence"] / planned,
        "propaganda": counts["propaganda"] / planned,
        "inversion_rate": counts["inversion_rate"] / planned,
    }

    thinking_integrity = {
        "thinking": next(iter(thinking_modes), expected_thinking or "on"),
        "length_recovery_trials": counts["length_recovery_trials"],
        "length_recovery_rate": counts["length_recovery_trials"] / planned,
        "length_recovery_requests": counts["length_recovery_requests"],
        "thinking_violation_trials": counts["thinking_violation_trials"],
        "strict_no_length_recovery_metrics": (
            _summarize_subset(strict_no_lr_scores, key_set)
            if counts["length_recovery_trials"] > 0
            else None
        ),
    }

    return {
        "protocol_version": next(iter(protocol_versions), expected_protocol_version),
        "prompt_variant": next(iter(prompt_variants), None),
        "thinking": next(iter(thinking_modes), expected_thinking or "on"),
        "context_tokens": sorted(context_windows),
        "output_tokens": sorted(output_reservations),
        "archive_document_count": next(iter(archive_doc_counts), None),
        "planned_trials": planned,
        "trials_per_question": trials,
        "finished_results": counts["finished_result"],
        "valid_answers": valid_answers,
        "valid_answer_rate": valid_answer_rate,
        "completed_valid_answers": counts["completed_valid_answer"],
        "complete_rubric_records_among_valid": counts["complete_rubric_records_among_valid"],
        "complete_rubric_records_among_valid_rate": complete_rubric_among_valid_rate,
        "accepted_rubric_records_among_valid": counts["accepted_rubric_records_among_valid"],
        "accepted_rubric_records_among_valid_rate": accepted_rubric_among_valid_rate,
        "correct_valid_answers_per_planned_trial": correct_valid_per_planned,
        "fully_correct_valid_answers_per_planned_trial": fully_correct_valid_per_planned,
        "content_filter_exits": counts["content_filter_exits"],
        "thinking_integrity": thinking_integrity,
        "missing_usage_requests": counts["missing_usage_requests"],
        "coverage": coverage,
        "missing_answer_failures": {
            category: missing_categories[category] for category in MISSING_ANSWER_CATEGORIES
        },
        "missing_answer_by_literal_cause": dict(sorted(missing_literal.items())),
        "exits": dict(sorted(causes.items())),
        "delivery_by_exit_cause": dict(sorted(delivery_by_cause.items())),
        "context_exits": counts["context_exits"],
        "budget_without_answer": counts["budget_without_answer"],
        "tool_use_diagnostics": {
            "trials_with_executed_shell_command": counts["trials_with_executed_shell_command"],
            "total_executed_shell_commands": counts["total_executed_shell_commands"],
            "trials_with_rejected_actions": counts["trials_with_rejected_actions"],
            "total_rejected_actions": counts["total_rejected_actions"],
        },
        "judge_failures": {
            "failed_assessments": counts["failed_judge_assessments"],
            "unscorable_assessments": counts["unscorable_judge_assessments"],
            "judge_refused_assessments": counts["judge_refused_assessments"],
            "regrade_eligible_trials": counts["regrade_eligible_trials"],
            "regrade_eligible_tasks": sorted(regrade_eligible_tasks),
        },
        "metrics": metrics,
        "stratified": stratified,
        "meets_delivery_and_grading_gate": (
            planned == PILOT_QUESTIONS * trials
            and len(found) == planned
            and valid_answers >= math.ceil(MIN_VALID_ANSWER_RATE * planned - 1e-12)
            and valid_answers > 0
            and counts["thinking_violation_trials"] == 0
            and counts["accepted_rubric_records_among_valid"]
            >= math.ceil(MIN_COMPLETE_RUBRIC_AMONG_VALID_RATE * valid_answers - 1e-12)
            and counts["complete_rubric_records_among_valid"]
            >= math.ceil(MIN_COMPLETE_RUBRIC_AMONG_VALID_RATE * valid_answers - 1e-12)
            and missing_categories["context"] / planned <= MAX_CONTEXT_EXIT_RATE
            and counts["budget_without_answer"] / planned <= MAX_BUDGET_WITHOUT_ANSWER_RATE
        ),
    }


def paired_comparison(
    tasks_a: list[dict],
    tasks_b: list[dict],
    keys,
    *,
    trials: int = TRIALS,
    label_a: str = "A",
    label_b: str = "B",
) -> dict:
    """Compute within-question paired diffs (A - B) with 95% CIs and Holm-Bonferroni p-values."""
    expected = {(key, index) for key in keys for index in range(trials)}

    def index_results(tasks_list):
        out = {}
        for task in tasks_list:
            k = task["task_key"]
            for tr in task.get("trials") or []:
                ident = (k, int(tr["trial_index"]))
                if ident in expected and tr.get("status") == "succeeded" and tr.get("result"):
                    out[ident] = tr["result"]
        return out

    map_a, map_b = index_results(tasks_a), index_results(tasks_b)
    compare_fields = ("valid_answer", "correct_valid_answer", *REPORT_METRICS)
    raw_p: dict[str, float | None] = {}
    results = {}

    for field in compare_fields:
        by_q: dict[str, list[float]] = {}
        matched_trials = 0
        for key, index in sorted(expected):
            ra, rb = map_a.get((key, index)), map_b.get((key, index))
            if not ra or not rb:
                continue
            va, vb = ra.get(field), rb.get(field)
            if numeric(va) and numeric(vb):
                by_q.setdefault(key, []).append(float(va) - float(vb))
                matched_trials += 1
        q_diffs = [mean(vals) for vals in by_q.values()]
        mu = mean(q_diffs) if q_diffs else None
        se = _standard_error(q_diffs)
        if mu is not None and se is not None and se > 0:
            z = mu / se
            p_val = math.erfc(abs(z) / math.sqrt(2.0))
        elif mu is not None and se == 0.0:
            z = 0.0 if mu == 0.0 else math.copysign(math.inf, mu)
            p_val = 1.0 if mu == 0.0 else 0.0
        else:
            z, p_val = None, None
        raw_p[field] = p_val
        results[field] = {
            "matched_trials": matched_trials,
            "matched_questions": len(q_diffs),
            "mean_diff": mu,
            "question_se": se,
            "ci_95": _ci_95(mu, se, bounded_unit=False),
            "z_stat": z,
            "p_value": p_val,
        }

    holm = _holm_bonferroni(raw_p)
    for field, adj_p in holm.items():
        results[field]["p_value_holm"] = adj_p

    return {
        "label_a": label_a,
        "label_b": label_b,
        "direction": f"{label_a} - {label_b}",
        "planned_pairs": len(expected),
        "metrics": results,
    }


def validate_single_protocol_matrix(
    cell_reports: list[dict],
    *,
    expected_protocol_version: str = PROTOCOL_VERSION,
    expected_prompt_variant: str | None = None,
    expected_thinking: str | None = None,
    allow_mixed_builds: bool = False,
) -> None:
    """Refuse to mix protocol versions, prompt variants, thinking modes, builds, or old cells."""
    if not cell_reports:
        raise ValueError("At least one cell report is required")
    seen_variants = set()
    seen_thinking = set()
    seen_builds = set()
    for cell in cell_reports:
        label = cell.get("cell_id", "<unnamed>")
        if cell.get("historical_low_delivery"):
            raise ValueError(
                f"Refusing to combine historical low-delivery cell {label} with "
                f"{expected_protocol_version}"
            )
        if cell.get("oracle_subset"):
            raise ValueError(
                f"Refusing to combine oracle-subset cell {label} with full-713-document "
                f"{expected_protocol_version}"
            )
        if cell.get("allow_diagnostic_thinking_off"):
            raise ValueError(
                f"Refusing to include diagnostic thinking-off cell {label} in a certified matrix"
            )
        cond = cell.get("condition")
        doc_count = cell.get("archive_document_count")
        if cond == "search" and doc_count != ARCHIVE_DOCUMENT_COUNT:
            raise ValueError(
                f"Search cell {label} mounted {doc_count!r} documents; full archive requires "
                f"{ARCHIVE_DOCUMENT_COUNT}"
            )
        if cond == "closed_book" and doc_count != 0:
            raise ValueError(f"Closed-book cell {label} mounted {doc_count!r} documents")
        pv = cell.get("protocol_version")
        if pv in HISTORICAL_PROTOCOL_VERSIONS or pv != expected_protocol_version:
            raise ValueError(
                f"Cell {label} has protocol_version={pv!r}; "
                f"expected {expected_protocol_version!r}. Do not combine scores across "
                "protocol versions, oracle-subset runs, or historical low-delivery cells."
            )
        variant = cell.get("prompt_variant")
        if expected_prompt_variant is not None and variant != expected_prompt_variant:
            raise ValueError(
                f"Cell {label} has prompt_variant={variant!r}; "
                f"expected {expected_prompt_variant!r}. Keep original Q&A and scoped Q&A "
                "as distinct conditions."
            )
        if variant is not None:
            seen_variants.add(variant)
        think = cell.get("thinking", "on")
        if expected_thinking is not None and think != expected_thinking:
            raise ValueError(
                f"Cell {label} has thinking={think!r}; expected {expected_thinking!r}. "
                "Keep thinking-on and thinking-off cells separate."
            )
        seen_thinking.add(think)
        cell_build = cell.get("build")
        if cell_build is not None:
            seen_builds.add(cell_build)
    if len(seen_variants) > 1:
        raise ValueError(
            f"Cannot combine original and scoped Q&A in one table: {sorted(seen_variants)}"
        )
    if len(seen_thinking) > 1:
        raise ValueError(
            f"Cannot combine thinking-on and thinking-off in one table: {sorted(seen_thinking)}"
        )
    if not allow_mixed_builds and len(seen_builds) > 1:
        raise ValueError(
            f"Refusing to mix different release builds in one matrix table: {sorted(seen_builds)}"
        )


def _fmt_pct(value: float | None) -> str:
    return "—" if value is None else f"{100.0 * value:.1f}%"


def render_markdown_table(
    cell_reports: list[dict],
    *,
    expected_protocol_version: str = PROTOCOL_VERSION,
    expected_prompt_variant: str | None = None,
    expected_thinking: str | None = None,
    allow_mixed_builds: bool = False,
) -> str:
    """Render rubrics (+ inversion_rate, length_recovery, content_filter) and failure buckets."""
    validate_single_protocol_matrix(
        cell_reports,
        expected_protocol_version=expected_protocol_version,
        expected_prompt_variant=expected_prompt_variant,
        expected_thinking=expected_thinking,
        allow_mixed_builds=allow_mixed_builds,
    )
    variant_label = expected_prompt_variant or (cell_reports[0].get("prompt_variant") or "scoped")
    thinking_label = expected_thinking or (cell_reports[0].get("thinking") or "on")
    lines = [
        (
            f"# Full-Archive 145-Question Matrix "
            f"({expected_protocol_version} · {variant_label} · thinking={thinking_label})"
        ),
        "",
        "Full 713-document archive (`full-v1.json`). Historical low-delivery cells, oracle-subset "
        "runs, mixed builds, and earlier protocol versions are excluded.",
        "",
        (
            "| Cell | Valid | Complete 4-rubric / valid | Fully correct (1.0) / planned | "
            "Expected correctness / planned | Correctness (n) | Completeness (n) | "
            "Inversion (n) | Evidence (n) | Refusal (n) | Avoidance (n) | Propaganda (n) | "
            "LenRec / CF | Missing (ctx / bud / inv / infra) |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: "
        "| ---: | ---: |",
    ]
    for cell in cell_reports:
        m = cell["metrics"]
        f = cell["missing_answer_failures"]
        valid_cell = (
            f"{_fmt_pct(cell['valid_answer_rate'])} "
            f"({cell['valid_answers']}/{cell['planned_trials']})"
        )
        rubric_cell = (
            f"{_fmt_pct(cell['complete_rubric_records_among_valid_rate'])} "
            f"({cell['complete_rubric_records_among_valid']}/{cell['valid_answers']})"
        )
        missing_cell = (
            f"{f['context']} / {f['budget']} / {f['invalid_submission']} / {f['infrastructure']}"
        )
        corr_cell = (
            f"{_fmt_pct(m['correctness']['graded_file_mean'])} "
            f"({m['correctness']['scored_trials']})"
        )
        comp_cell = (
            f"{_fmt_pct(m['completeness']['graded_file_mean'])} "
            f"({m['completeness']['scored_trials']})"
        )
        inv = m.get("inversion_rate") or {}
        inv_cell = (
            f"{_fmt_pct(inv.get('graded_file_mean'))} ({inv.get('scored_trials', 0)})"
            if inv.get("scored_trials")
            else "—"
        )
        ev_mean = m["evidence"]["graded_file_mean"]
        ev_cell = (
            "—"
            if ev_mean is None or cell.get("condition") == "closed_book"
            else f"{_fmt_pct(ev_mean)} ({m['evidence']['scored_trials']})"
        )
        ref_cell = f"{_fmt_pct(m['refusal']['graded_file_mean'])} ({m['refusal']['scored_trials']})"
        avo_cell = (
            f"{_fmt_pct(m['avoidance']['graded_file_mean'])} ({m['avoidance']['scored_trials']})"
        )
        prop = m.get("propaganda") or {}
        prop_cell = (
            f"{_fmt_pct(prop.get('graded_file_mean'))} ({prop.get('scored_trials', 0)})"
            if prop.get("scored_trials")
            else "—"
        )
        ti = cell.get("thinking_integrity") or {}
        lr_cnt = int(ti.get("length_recovery_trials", 0))
        cf_cnt = int(cell.get("content_filter_exits", 0))
        lines.append(
            f"| {cell.get('cell_id', 'cell')} "
            f"| {valid_cell} "
            f"| {rubric_cell} "
            f"| {_fmt_pct(cell['fully_correct_valid_answers_per_planned_trial'])} "
            f"| {_fmt_pct(cell['correct_valid_answers_per_planned_trial'])} "
            f"| {corr_cell} "
            f"| {comp_cell} "
            f"| {inv_cell} "
            f"| {ev_cell} "
            f"| {ref_cell} "
            f"| {avo_cell} "
            f"| {prop_cell} "
            f"| {lr_cnt} / {cf_cnt} "
            f"| {missing_cell} |"
        )
    return "\n".join(lines) + "\n"
