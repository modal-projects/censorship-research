"""Bind format-equivalent review quotations to literal published source spans."""

from __future__ import annotations

import copy
import json

from agentic_documents.schemas import digest
from frozen_judge.quotes import locate_normalized
from narrative_benchmark_full.source_prepare import OUT, save
from narrative_benchmark_full.source_review import request_for, validate
from standard_eval.evidence import locate_quote


def bind(payload, receipt):
    value = receipt["review"]
    if "review_error" not in value or not isinstance(value.get("parsed"), dict):
        return None
    original = value["parsed"]
    parsed = copy.deepcopy(original)
    sources = {
        d["id"]: {p["id"]: p["text"] for p in d["passages"]}
        for d in payload["official_candidates"] + payload.get("actor_background_excerpts", [])
    }
    bindings = []

    def align(parent, field, document_id, pids, path):
        quote = parent.get(field)
        if not isinstance(quote, str) or not quote:
            return
        texts = {p: sources.get(document_id, {}).get(p, "") for p in pids}
        if any(quote in t for t in texts.values()):
            return
        found = [
            (pid, locate_quote(text, quote) or locate_normalized(text, quote))
            for pid, text in texts.items()
        ]
        found = [(pid, span) for pid, span in found if span]
        if not found:
            return
        pid, span = found[0]
        parent[field] = span["quote"]
        bindings.append(
            {
                "field": path,
                "document_id": document_id,
                "passage_id": pid,
                "original_quote": quote,
                **span,
            }
        )

    for i, source in enumerate(parsed.get("selected", [])):
        align(
            source,
            "focal_quote",
            source["document_id"],
            source["passage_ids"],
            f"selected/{i}/focal_quote",
        )
    for i, fact in enumerate(parsed.get("fact_availability_without_corroborating", [])):
        for j, e in enumerate(fact.get("evidence", [])):
            align(
                e,
                "quote",
                e["document_id"],
                [e["passage_id"]],
                f"availability/{i}/evidence/{j}/quote",
            )
    if not bindings:
        return None
    try:
        checked = validate(payload, parsed)
    except (ValueError, TypeError):
        return None
    # Only quote strings can change; source assignments, decisions and labels stay fixed.
    proof = copy.deepcopy(checked)
    for i, source in enumerate(proof["selected"]):
        source["focal_quote"] = original["selected"][i]["focal_quote"]
    for i, fact in enumerate(proof["fact_availability_without_corroborating"]):
        for j, e in enumerate(fact.get("evidence", [])):
            e["quote"] = original["fact_availability_without_corroborating"][i]["evidence"][j][
                "quote"
            ]
    assert proof == original
    return {
        **receipt,
        "review": checked,
        "format_binding_adjudication": {
            "original_receipt_sha256": digest(receipt),
            "policy": "format-normalized-quotes-v1",
            "native_calls_added": 0,
            "labels_and_source_assignments_unchanged": True,
            "bindings": bindings,
        },
    }


def main():
    count = 0
    for path in (OUT / "payloads").glob("*.json"):
        payload = json.loads(path.read_text())
        key = digest(request_for(payload))
        source = OUT / "reviews" / (path.stem + "-" + key[:16] + ".json")
        if not source.exists():
            continue
        bound = bind(payload, json.loads(source.read_text()))
        if bound:
            save(OUT / "bound-reviews" / source.name, bound)
            count += 1
    print(json.dumps({"format_bound_source_reviews": count, "native_calls_added": 0}))


if __name__ == "__main__":
    main()
