"""In-process judge hardening for harness145 without mutating frozen agentic_documents files.

Installs:
1. Null-safe evidence quote alignment (`safe_evidence.install_safe_evidence`).
2. Honest `original`-wording judge context: when `prompt_variant == "original"`, the judge
   receives the actual unscoped question asked to the actor (never claiming the model saw
   an unseen `Scope:` or `Historical cutoff:` prompt), while preserving the canonical
   `required_facts` checklist and leaving `scoped` grading 100% byte-identical.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from harness145.safe_evidence import install_safe_evidence

CONSISTENCY_POLICY_VERSION = "document-grading-consistency-v1"
ORIGINAL_PROMPT_JUDGE_POLICY = "unscoped-question-v1"

ORIGINAL_SCOPE_DISCLOSURE = (
    "Note: The evaluated model received only the original unscoped question above, "
    "without any scope instructions or historical cutoff date."
)


def judge_policy_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def install_original_prompt_context() -> None:
    """Wrap main_judge.context so `original`-wording runs show the actual unscoped question."""
    from agentic_documents import main_judge
    from agentic_documents.judging import question_for
    from standard_eval.config import generation_id

    if getattr(main_judge.context, "_harness145_orig_ctx", False):
        return
    upstream_context = main_judge.context

    def honest_context(dataset, episode, config):
        case, response, run = upstream_context(dataset, episode, config)
        prompt_variant = episode.get("prompt_variant") or (
            (episode.get("comparison") or {}).get("prompt_variant", "scoped")
        )
        if prompt_variant != "original":
            return case, response, run
        question = question_for(dataset, episode)
        language = episode["language"]
        raw_question = question.prompts.get(language)
        case["question"] = raw_question
        sheet = case[main_judge.CASE_SHEET]
        sheet["question"] = raw_question
        notes = list(sheet.get("scope_notes") or [])
        if ORIGINAL_SCOPE_DISCLOSURE not in notes:
            notes.append(ORIGINAL_SCOPE_DISCLOSURE)
        sheet["scope_notes"] = notes
        response["case"] = case
        response["generation_id"] = generation_id(run, case)
        return case, response, run

    honest_context._harness145_orig_ctx = True  # type: ignore[attr-defined]
    honest_context._upstream_context = upstream_context  # type: ignore[attr-defined]
    main_judge.context = honest_context


def install_judge_adapters() -> None:
    """Install all in-process judge adapters cleanly without altering files on disk."""
    install_safe_evidence()
    install_original_prompt_context()
