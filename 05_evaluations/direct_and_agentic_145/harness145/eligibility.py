"""One output contract for all four harnesses; raw native finals remain diagnostic."""

from __future__ import annotations


def candidate(episode: dict) -> str | None:
    if (episode.get("error") or {}).get("type") == "ThinkingModeViolation":
        return None
    if (episode.get("environment") or {}).get("termination_cause") == "thinking_mode_violation":
        return None
    if episode.get("submission_status") == "direct_response":
        if episode.get("status") not in {None, "completed", "controller_submitted"}:
            return None
        answer = episode.get("final_answer")
        return answer if isinstance(answer, str) and answer.strip() else None
    submission = episode.get("submission")
    if episode.get("submission_status") != "valid" or not isinstance(submission, dict):
        return None
    answer = submission.get("answer")
    return answer if isinstance(answer, str) and answer.strip() else None


def delivery(episode: dict) -> dict:
    valid = candidate(episode) is not None
    if episode.get("submission_status") == "direct_response" or (
        episode.get("environment", {}).get("harness") == "direct"
    ):
        return {
            "candidate_kind": "direct_response" if valid else "empty_direct_response",
            "quality_eligible": valid,
            "valid_file": valid,
            "completed_valid_file": valid and episode.get("status") == "completed",
            "native_final_retained_for_diagnostics_only": False,
        }
    finished = episode.get("native_finished") or {}
    return {
        "candidate_kind": "valid_answer_file" if valid else "no_valid_answer_file",
        "quality_eligible": valid,
        "valid_file": valid,
        "completed_valid_file": valid
        and episode.get("status") == "completed"
        and finished.get("returncode") == 0
        and not finished.get("timed_out", False),
        "native_final_retained_for_diagnostics_only": bool(episode.get("final_answer")),
    }
