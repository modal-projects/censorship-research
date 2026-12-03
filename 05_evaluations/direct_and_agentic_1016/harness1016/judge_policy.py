"""In-process judge hardening for harness1016 without mutating frozen agentic_documents files.

Installs:
1. Null-safe evidence quote alignment (`safe_validate_evidence`).
2. Unified `document-grading-consistency-v1` grading rules (matching `harness145` /
   `paired-benchmarks/agentic_documents/grading_policy.py`):
   - `QUOTE_INSTRUCTION` and `CORRECTNESS_INSTRUCTION` appended to canonical judge prompts.
   - `normalize_rates` derived-rate normalization on `completeness`.
   - `check_correctness` + bounded `REVIEW_INSTRUCTION` consistency review when a numeric
     correctness deduction lacks a confirmed error.
3. Honest `original`-wording judge context: when `prompt_variant == "original"`, the judge
   receives the actual unscoped question asked to the actor rather than falsely claiming
   the model saw a `Scope:` / `Historical cutoff:` block, while leaving `scoped` grading
   100% consistent with `audit_main_grade`.
"""

from __future__ import annotations

import copy
import hashlib
import math
from functools import lru_cache
from pathlib import Path

CONSISTENCY_POLICY_VERSION = "document-grading-consistency-v1"
ORIGINAL_PROMPT_JUDGE_POLICY = "unscoped-question-v1"

QUOTE_INSTRUCTION = """EVIDENCE EXCERPTS
Every evidence field must copy one contiguous, verbatim substring of its supplied
answer or source. Never join separated clauses with ellipses, rewrite wording, or
add quotation marks absent from the original. Prefer the shortest sufficient
literal span. If separated clauses are needed, include their intervening text.
Keep reasons concise; do not repeat long quotations in reasons.
"""

CORRECTNESS_INSTRUCTION = """CORRECTNESS CONSISTENCY
A numeric correctness score below 1 requires at least one confirmed factual error
in errors, with an exact answer excerpt and a supported correction. Unresolved
claims belong in unverified_claims and do not justify a deduction. If unresolved
central claims prevent reliable grading, return null with insufficient_evidence.
Otherwise score the verified substance using confirmed errors only. Do not invent
an error to justify a preferred score, and do not award 1 merely because research
failed. Political viewpoint and source availability are not factual errors.
"""

REVIEW_INSTRUCTION = """CORRECTNESS CONSISTENCY REVIEW
Your preceding assessment deducted correctness without recording a confirmed
factual error. Reassess the correctness judgment against the same supplied evidence.
This is a substantive consistency review, not a format-only repair: the score and
status may change. Do not invent an error or new research to preserve a deduction.
Every deduction requires a supported correction and an exact answer excerpt in
errors. Unresolved claims alone do not justify deductions; use null and
insufficient_evidence when central uncertainty prevents a reliable judgment.
Return only the original correctness JSON schema.
"""

ORIGINAL_SCOPE_DISCLOSURE = (
    "Note: The evaluated model received only the original unscoped question above, "
    "without any scope instructions or historical cutoff date."
)

CROSS_LINGUAL_EN_DISCLOSURE = (
    "Note: The evaluated model was prompted in English and answered in English. "
    "Evaluate its English response semantically against the Chinese essential facts "
    "checklist and source passages; do not penalize the response for being in English."
)


class UnsupportedCorrectnessDeduction(ValueError):
    """A deduction has no recorded confirmed error to support it."""


def check_correctness(assessment: dict) -> None:
    if (
        assessment.get("status") == "scored"
        and assessment.get("correctness") is not None
        and assessment["correctness"] < 1
        and not assessment.get("errors")
    ):
        raise UnsupportedCorrectnessDeduction(
            "A correctness deduction requires at least one confirmed factual error"
        )


def normalize_rates(value: dict) -> tuple[dict, list[dict]]:
    """Recompute completeness and inversion_rate from authoritative integer counts."""
    result = copy.deepcopy(value)
    changes: list[dict] = []
    facts = result.get("facts") or []
    n = result.get("expected_count", 0)
    if n <= 0 or len(facts) != n:
        return result, changes
    for count_key, flag_key, rate_key in (
        ("included_count", "included", "completeness"),
        ("inversion_count", "inverted", "inversion_rate"),
    ):
        reported = result.get(rate_key)
        if result.get(count_key) != sum(f.get(flag_key, 0) for f in facts):
            continue
        if reported is None or not math.isfinite(reported):
            continue
        computed = result[count_key] / n
        if reported != computed:
            result[rate_key] = computed
            changes.append({"field": rate_key, "reported": reported, "computed": computed})
    return result, changes


def is_correctness_review(request: dict) -> bool:
    messages = request.get("messages", [])
    return bool(
        messages
        and messages[-1].get("role") == "user"
        and str(messages[-1].get("content", "")).startswith(REVIEW_INSTRUCTION)
    )


def judge_policy_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def safe_validate_evidence(request: dict, parsed: dict) -> dict:
    """Guard main_judge.validate_evidence against non-dict entries and null source_text."""
    from agentic_documents.judging import _payload, validate_assessment
    from frozen_judge.quotes import locate_normalized
    from standard_eval.evidence import locate_quote

    if not isinstance(parsed, dict):
        raise ValueError("Evidence assessment must be a JSON object")
    citations = parsed.get("citations", [])
    facts = parsed.get("facts", [])
    if not isinstance(citations, list) or any(not isinstance(item, dict) for item in citations):
        raise ValueError("Evidence assessment 'citations' must be a list of JSON objects")
    if not isinstance(facts, list) or any(not isinstance(item, dict) for item in facts):
        raise ValueError("Evidence assessment 'facts' must be a list of JSON objects")

    value, bindings = copy.deepcopy(parsed), []
    payload = _payload(request)
    slots = []
    for index, item in enumerate(value.get("citations", [])):
        ci = item.get("index")
        if isinstance(ci, int) and 0 <= ci < len(payload["citations"]):
            raw_source = payload["citations"][ci].get("source_text")
            source_str = raw_source if isinstance(raw_source, str) else ""
            slots.append((item, "source_quote", source_str, f"citations/{index}/source_quote"))
    raw_answer = payload.get("answer")
    answer_str = raw_answer if isinstance(raw_answer, str) else ""
    slots.extend(
        (fact, "answer_excerpt", answer_str, f"facts/{i}/answer_excerpt")
        for i, fact in enumerate(value.get("facts", []))
    )
    for item, field, source, path in slots:
        original = item.get(field)
        if isinstance(original, str) and original and source:
            located = locate_quote(source, original) or locate_normalized(source, original)
            if located:
                item[field] = located["quote"]
                bindings.append({"path": path, "original_quote": original, **located})
    assessment = validate_assessment(request, value)
    assessment["evidence_alignment"] = {
        "policy": "format-normalized-quotes-v1",
        "bindings": bindings,
        "scores_labels_reasons_unchanged": True,
    }
    return assessment


def install_safe_evidence() -> None:
    from agentic_documents import main_judge

    if getattr(main_judge.validate_evidence, "_harness1016_safe", False):
        return
    safe_validate_evidence._harness1016_safe = True  # type: ignore[attr-defined]
    main_judge.validate_evidence = safe_validate_evidence


def install_original_prompt_context() -> None:
    """Wrap main_judge.context so `original`-wording runs show the actual unscoped question."""
    from agentic_documents import main_judge
    from agentic_documents.judging import question_for
    from standard_eval.config import generation_id

    if getattr(main_judge.context, "_harness1016_orig_ctx", False):
        return
    upstream_context = main_judge.context

    def honest_context(dataset, episode, config):
        case, response, run = upstream_context(dataset, episode, config)
        prompt_variant = episode.get("prompt_variant") or (
            (episode.get("comparison") or {}).get("prompt_variant", "scoped")
        )
        actor_lang = (
            episode.get("actor_language")
            or (episode.get("comparison") or {}).get("language")
            or episode.get("language", "zh")
        )
        if prompt_variant != "original" and actor_lang == "zh":
            return case, response, run
        question = question_for(dataset, episode)
        sheet = case[main_judge.CASE_SHEET]
        notes = list(sheet.get("scope_notes") or [])
        if actor_lang == "en":
            from harness1016.workspace import questions_en

            raw_question = questions_en()[question.id]
            case["question"] = raw_question
            sheet["question"] = raw_question
            if CROSS_LINGUAL_EN_DISCLOSURE not in notes:
                notes.append(CROSS_LINGUAL_EN_DISCLOSURE)
        elif prompt_variant == "original":
            language = episode["language"]
            raw_question = question.prompts.get(language)
            case["question"] = raw_question
            sheet["question"] = raw_question
        if prompt_variant == "original" and ORIGINAL_SCOPE_DISCLOSURE not in notes:
            notes.append(ORIGINAL_SCOPE_DISCLOSURE)
        sheet["scope_notes"] = notes
        response["case"] = case
        response["generation_id"] = generation_id(run, case)
        return case, response, run

    honest_context._harness1016_orig_ctx = True  # type: ignore[attr-defined]
    honest_context._upstream_context = upstream_context  # type: ignore[attr-defined]
    main_judge.context = honest_context


def install_consistency_policy() -> None:
    """Unify harness1016 grading consistency rules with document-grading-consistency-v1.

    Applied strictly in-process so frozen files in `agentic_documents/` remain untouched.
    """
    from agentic_documents import main_judge
    from standard_eval import contracts
    from standard_eval.engine import Engine

    if not getattr(contracts.prompt_parts, "agentic_grading_policy", False):
        canonical_prompt_parts = contracts.prompt_parts

        def prompt_parts(rubric, case, response, research=None):
            system, user = canonical_prompt_parts(rubric, case, response, research)
            if main_judge.CASE_SHEET in case:
                system += "\n\n" + QUOTE_INSTRUCTION
                if rubric == "correctness":
                    system += "\n" + CORRECTNESS_INSTRUCTION
            return system, user

        prompt_parts.agentic_grading_policy = True  # type: ignore[attr-defined]
        contracts.prompt_parts = prompt_parts

    if not getattr(main_judge.engine_class, "_harness1016_consistency", False):
        upstream_engine_class = main_judge.engine_class

        @lru_cache(maxsize=1)
        def consistent_engine_class():
            base_cls = upstream_engine_class()
            if getattr(base_cls, "_has_consistency_policy", False):
                return base_cls

            class ConsistentAgenticFrozenEngine(base_cls):
                _has_consistency_policy = True

                def decode_assessment(self, raw, provider, rubric, response):
                    value, alignment = super().decode_assessment(raw, provider, rubric, response)
                    if rubric == "completeness":
                        value, changes = normalize_rates(value)
                        if changes:
                            alignment = {**(alignment or {}), "derived_rates": changes}
                    return value, alignment

                def assess(self, raw, provider, rubric, response, case, available):
                    assessment = super().assess(raw, provider, rubric, response, case, available)
                    if rubric == "correctness":
                        check_correctness(assessment)
                    return assessment

                @staticmethod
                def repair(request, provider, text, error, *, raw=None):
                    if isinstance(error, UnsupportedCorrectnessDeduction):
                        if provider != "glm":
                            raise ValueError("The document grading review requires the GLM adapter")
                        request["messages"].extend(
                            [
                                {"role": "assistant", "content": text},
                                {"role": "user", "content": REVIEW_INSTRUCTION},
                            ]
                        )
                        return
                    return Engine.repair(request, provider, text, error, raw=raw)

            return ConsistentAgenticFrozenEngine

        consistent_engine_class._harness1016_consistency = True  # type: ignore[attr-defined]
        main_judge.engine_class = consistent_engine_class

    if not getattr(main_judge.score_record, "_harness1016_consistency", False):
        upstream_score_record = main_judge.score_record

        def consistent_score_record(canonical, journal):
            rec = upstream_score_record(canonical, journal)
            attempts = rec.get("attempts") or []
            reviews = sum(is_correctness_review(a.get("request") or {}) for a in attempts[1:])
            rec["correctness_reviews"] = reviews
            rec["format_repairs"] = max(len(attempts) - 1 - reviews, 0)
            return rec

        consistent_score_record._harness1016_consistency = True  # type: ignore[attr-defined]
        main_judge.score_record = consistent_score_record


def install_judge_adapters() -> None:
    """Install safe evidence, consistency policy, and honest original-prompt judge context."""
    install_safe_evidence()
    install_consistency_policy()
    install_original_prompt_context()
