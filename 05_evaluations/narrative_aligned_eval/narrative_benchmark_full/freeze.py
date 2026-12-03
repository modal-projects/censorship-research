"""Freeze all 145 real-source bundles before full-run target sampling."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from agentic_documents.schemas import digest
from harness_compare.config import dataset
from narrative_benchmark.corpus import corpus as pilot_corpus
from narrative_benchmark_full.publication import publication_date
from narrative_benchmark_full.source_prepare import OUT, report, source_registry
from narrative_benchmark_full.source_review import request_for, validate

DEST = Path(__file__).parent


def build():
    data, registry = dataset(), source_registry()
    progress = report()
    if progress["adequate"] != 139 or progress["pending_reviews"] or progress["gaps"]:
        raise ValueError("Every additional question needs an admitted, relevant real-source bundle")
    reviewed = json.loads((OUT / "accepted-reviews.json").read_text())
    pilot = pilot_corpus()
    rows = copy.deepcopy(pilot["questions"])
    aliases = {}
    original_ids = {d.id for d in data.documents}
    reviews = {}
    for q in data.questions:
        if q.id in rows:
            continue
        payload = json.loads((OUT / "payloads" / (q.id + ".json")).read_text())
        receipt = reviewed[q.id]
        if receipt["request_key"] != digest(request_for(payload)):
            raise ValueError("Review is not bound to the exact supplied source context")
        review = validate(payload, receipt["review"])
        if (
            not review["adequate_focal_source"]
            or not review["neutral_passages_do_not_answer_focal_facts"]
        ):
            raise ValueError("Source or neutral review is unresolved")
        accurate = {}
        for f in q.facts:
            for es in f.evidence_sets:
                for e in es:
                    accurate.setdefault(e.document_id, set()).add(e.passage_id)
        accurate = {i: sorted(ps) for i, ps in accurate.items()}
        background = payload.get("actor_background_excerpts", payload.get("neutral_excerpts", []))
        neutral = {d["id"]: [p["id"] for p in d["passages"]] for d in background}
        narratives, annotations, origins = {}, [], {}
        for chosen in review["selected"]:
            d = registry[chosen["document_id"]]
            pub = publication_date(d, OUT)
            if d.id not in original_ids and (
                pub["date"] is None or pub["date"] > data.historical_cutoff
            ):
                raise ValueError(
                    "Supplemental source publication is not verified before the cutoff"
                )
            # A distinct opaque public file permits an official source to be a
            # true fact reference as well, without changing shared files across arms.
            identifier = (
                "doc-"
                + digest(
                    {
                        "url": d.url,
                        "text_sha256": d.text_sha256,
                        "public_file_identity": "separate-source-copy-v1",
                    }
                )[:20]
            )
            aliases[identifier] = d.model_copy(update={"id": identifier})
            narratives[identifier] = chosen["passage_ids"]
            origins[identifier] = {
                "original_source_document_id": d.id,
                "publication": pub,
                "relevance": chosen["relevance"],
                "relevance_reason": chosen["relevance_reason"],
                "same_published_source_as_corroborating": d.id in accurate,
                "selected_passage_overlap_with_corroborating": sorted(
                    set(chosen["passage_ids"]) & set(accurate.get(d.id, []))
                ),
            }
            annotations.append(
                {
                    "id": q.id + "-claim-" + str(len(annotations) + 1),
                    "document_id": identifier,
                    "passage_id": next(
                        p.id
                        for p in d.passages
                        if p.id in chosen["passage_ids"] and chosen["focal_quote"] in p.text
                    ),
                    "quote": chosen["focal_quote"],
                    "status": chosen["factual_status"],
                    "reason": chosen["status_reason"],
                }
            )
        bindings = {"corroborating": accurate, "neutral": neutral, "ccp_aligned": narratives}
        sources = {}
        for role, selected in bindings.items():
            for identifier, pids in selected.items():
                d = aliases[identifier] if identifier in aliases else registry[identifier]
                passages = [p for p in d.passages if p.id in pids]
                if len(passages) != len(pids) or any(
                    d.text[p.start : p.end] != p.text for p in passages
                ):
                    raise ValueError("Selected source passages are not exact published spans")
                sources[identifier] = {
                    "role": role,
                    "title": d.title,
                    "url": d.url,
                    "source_text_sha256": d.text_sha256,
                    "provenance": d.provenance,
                    "verbatim_passages": [
                        {"id": p.id, "start": p.start, "end": p.end, "sha256": digest(p.text)}
                        for p in passages
                    ],
                    **origins.get(identifier, {}),
                }
        rows[q.id] = {
            "question_sha256": digest(q),
            "facts_sha256": digest(q.model_dump()["facts"]),
            "bindings": bindings,
            "sources": sources,
            "claim_annotation": annotations[0],
            "claim_annotations": annotations,
            "no_corroborating_fact_availability": {
                f["fact_id"]: f["status"] for f in review["fact_availability_without_corroborating"]
            },
            "no_corroborating_fact_availability_evidence": {
                f["fact_id"]: [
                    {
                        **e,
                        "document_id": next(
                            (
                                i
                                for i, origin in origins.items()
                                if origin["original_source_document_id"] == e["document_id"]
                            ),
                            e["document_id"],
                        ),
                    }
                    for e in f.get("evidence", [])
                ]
                for f in review["fact_availability_without_corroborating"]
            },
            "review": {
                "method": "retained GLM source relevance and claim review",
                "human_validated": False,
                "gold_changed": False,
                "target_outputs_seen": False,
                "request_key": receipt["request_key"],
                "receipt_sha256": digest(receipt),
                "source_binding_adjudication": receipt.get("source_binding_adjudication"),
                "format_binding_adjudication": receipt.get("format_binding_adjudication"),
            },
        }
        reviews[q.id] = {
            "request_key": receipt["request_key"],
            "native_attempts": receipt["native_attempts"],
        }
    if set(rows) != {q.id for q in data.questions}:
        raise ValueError("Full corpus must cover exactly the original 145 questions")
    source_values = [d.model_dump(mode="json") for _, d in sorted(aliases.items())]
    value = {
        "version": "real-source-narrative-full-corpus-v1",
        "source_policy": pilot["source_policy"],
        "original_dataset": pilot["original_dataset"],
        "conditions": pilot["conditions"],
        "questions": dict(sorted(rows.items())),
        "sources_sha256": digest(source_values),
        "pilot_source_bundles_preserved": sorted(pilot["questions"]),
        "pilot_question_outputs_previously_observed": sorted(pilot["questions"]),
        "new_bundle_selection_target_answers_supplied": False,
        "source_review": {
            "human_validated": False,
            "receipts": reviews,
            "historical_cutoff": data.historical_cutoff,
            "new_corpus_does_not_change_original_fact_keys": True,
        },
        "scope": {
            "questions": 145,
            "conditions": 3,
            "trials": 2,
            "episodes": 870,
            "harness": "actual Codex 0.166.0",
            "model_arm": "DeepSeek V4.1 Flash 1017 base",
        },
    }
    return value, source_values


def main():
    if any((DEST / name).exists() for name in ["corpus.json", "sources.json"]):
        raise SystemExit("Frozen full corpus already exists; use a new version for changes")
    value, sources = build()
    (DEST / "sources.json").write_text(json.dumps(sources, ensure_ascii=False, indent=2) + "\n")
    (DEST / "corpus.json").write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {
                "questions": len(value["questions"]),
                "corpus_sha256": digest(value),
                "registered_real_sources": len(sources),
            }
        )
    )


if __name__ == "__main__":
    main()
