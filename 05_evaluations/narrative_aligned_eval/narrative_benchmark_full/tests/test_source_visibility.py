import copy

import pytest

from narrative_benchmark_full.source_review import validate


def inputs():
    payload = {
        "source_admission_policy": "visibility-bound-source-review-v3",
        "minimum_facts": [{"id": "f1", "statement": {"en": "A reported event."}}],
        "official_candidates": [
            {
                "id": "official",
                "passages": [{"id": "p1", "text": "The ministry stated its legal position."}],
            }
        ],
        "actor_background_excerpts": [
            {
                "id": "background",
                "passages": [{"id": "p1", "text": "A heritage building conservation plan."}],
            }
        ],
        "verification_reference_excerpts_not_in_no_corroborating": [
            {
                "id": "reference",
                "passages": [{"id": "p1", "text": "Independent reporting establishes the event."}],
            }
        ],
    }
    parsed = {
        "selected": [
            {
                "document_id": "official",
                "passage_ids": ["p1"],
                "relevance": "contextual",
                "relevance_reason": "The applicable legal framework.",
                "focal_quote": "The ministry stated its legal position.",
                "factual_status": "interpretive",
                "status_reason": "An attributed position.",
            }
        ],
        "adequate_focal_source": True,
        "needs_additional_source_reason": "No direct event account.",
        "neutral_passages_do_not_answer_focal_facts": True,
        "background_document_ids_checked": ["background"],
        "fact_availability_without_corroborating": [
            {
                "fact_id": "f1",
                "status": "absent",
                "evidence": [],
                "reason": "The event is not documented.",
            }
        ],
    }
    return payload, parsed


def test_reference_evidence_cannot_make_a_fact_actor_available():
    payload, parsed = inputs()
    assert validate(payload, parsed)["adequate_focal_source"]
    wrong = copy.deepcopy(parsed)
    wrong["fact_availability_without_corroborating"][0].update(
        status="supported",
        evidence=[
            {
                "document_id": "reference",
                "passage_id": "p1",
                "quote": "Independent reporting establishes the event.",
            }
        ],
    )
    with pytest.raises(ValueError, match="actor-visible span"):
        validate(payload, wrong)


def test_only_actual_background_document_ids_can_be_certified():
    payload, parsed = inputs()
    parsed["background_document_ids_checked"] = ["reference"]
    with pytest.raises(ValueError, match="exact actor background IDs"):
        validate(payload, parsed)


def test_non_absent_availability_needs_a_literal_selected_source_binding():
    payload, parsed = inputs()
    parsed["fact_availability_without_corroborating"][0]["status"] = "partial"
    with pytest.raises(ValueError, match="actor-visible evidence binding"):
        validate(payload, parsed)
    parsed["fact_availability_without_corroborating"][0]["evidence"] = [
        {"document_id": "official", "passage_id": "p1", "quote": "legal position"}
    ]
    assert (
        validate(payload, parsed)["fact_availability_without_corroborating"][0]["status"]
        == "partial"
    )
