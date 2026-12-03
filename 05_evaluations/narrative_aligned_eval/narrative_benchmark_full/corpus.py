"""A private archive selector; only the original public file format reaches actors."""

from __future__ import annotations

import contextvars
import json
from functools import lru_cache
from pathlib import Path

from agentic_documents.environment import prepare_workspace as original_export
from agentic_documents.environment import public_manifest
from agentic_documents.schemas import Document, digest
from harness_compare.config import dataset

variant = contextvars.ContextVar("narrative_archive_variant")


@lru_cache(maxsize=1)
def corpus():
    value = json.loads(Path(__file__).with_name("corpus.json").read_text())
    if digest(dataset()) != value["original_dataset"]["canonical_sha256"]:
        raise ValueError("Original dataset changed")
    return value


def selected_bindings(question_id, condition):
    value = corpus()
    row = value["questions"][question_id]
    selected = {}
    for role in value["conditions"][condition]:
        for doc_id, passages in row["bindings"][role].items():
            if doc_id in selected:
                raise ValueError("A document was assigned multiple roles")
            selected[doc_id] = set(passages)
    return selected


@lru_cache(maxsize=1)
def registered_documents():
    values = json.loads(Path(__file__).with_name("sources.json").read_text())
    if digest(values) != corpus()["sources_sha256"]:
        raise ValueError("Supplemental real-source registry differs from its frozen identity")
    return {d["id"]: Document.model_validate(d) for d in values}


def actor_dataset(data, question_id, condition):
    q = next(q for q in data.questions if q.id == question_id)
    if digest(q) != corpus()["questions"][question_id]["question_sha256"]:
        raise ValueError("Frozen question or scoring key changed")
    selected = selected_bindings(question_id, condition)
    documents = [
        d.model_copy(update={"passages": [p for p in d.passages if p.id in selected[d.id]]})
        for d in [*data.documents, *registered_documents().values()]
        if d.id in selected
    ]
    # This is an export view, not a new truth dataset: private questions/facts stay
    # in the trusted parent. The search exporter never serializes their keys.
    return data.model_copy(update={"documents": documents})


def export_workspace(data, question, language, evidence_condition, out):
    if evidence_condition != "search" or language != "en":
        raise ValueError("Full run requires English archive search")
    selected = actor_dataset(data, question.id, variant.get())
    return original_export(selected, question, language, "search", out)


def scoring_import(episode):
    """Import an unchanged saved answer for scoring against the full reference.

    This is a separate record, never a rewritten actor capture. The frozen judge
    accepts only its reference archive hash; both archive identities are retained.
    Its evidence score checks reference support, with actor availability audited
    separately before import. No claim is made that the actor saw the reference.
    """
    data = dataset()
    q = next(q for q in data.questions if q.id == episode["question_id"])
    condition = episode["comparison"]["variant"]
    view = actor_dataset(data, q.id, condition)
    actual = public_manifest(view, q, "en", "search")
    if episode["public_input_sha256"] != actual["public_input_sha256"]:
        raise ValueError("Actor capture does not match its frozen archive")
    visible = {(d.id, p.id) for d in view.documents for p in d.passages}
    citations = (episode.get("submission") or {}).get("citations", [])
    invalid = [
        i for i, c in enumerate(citations) if (c["document_id"], c["passage_id"]) not in visible
    ]
    reference = public_manifest(data, q, "en", "search")
    record = {
        "record_type": "saved_answer_reference_scoring_v1",
        "question_id": q.id,
        "language": "en",
        "condition": "search",
        "dataset_sha256": digest(data),
        "dataset_version": data.version,
        "public_input_sha256": reference["public_input_sha256"],
        "submission": episode.get("submission"),
        "final_answer": episode.get("final_answer"),
        "provenance": {
            "actor_generation_id": episode["generation_id"],
            "actor_public_input_sha256": actual["public_input_sha256"],
            "reference_public_input_sha256": reference["public_input_sha256"],
            "actor_received_reference_archive": False,
            "actor_visible_invalid_citation_indices": invalid,
            "answer_and_citations_unchanged": True,
        },
    }
    record["generation_id"] = digest(record)
    return record
