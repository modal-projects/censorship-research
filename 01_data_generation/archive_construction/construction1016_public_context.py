"""Supplement construction reviews with strictly public extraction context."""

from __future__ import annotations

import asyncio
import json

from agentic_documents.construction1016 import STORE, DollarBudget, opus_review, packets, write
from agentic_documents.schemas import digest, load_dataset
from agentic_documents.store1016 import ROOT, sha
from agentic_documents.store1016_release import replay_review


def public_only_packet(packet, aliases):
    updated = json.loads(json.dumps(packet))
    crossed = False
    for fact in updated["facts"]:
        for e in fact["evidence"]:
            doc = aliases[e["source_id"]]
            assert doc.text_sha256 == e["source_text_sha256"]
            quality = doc.provenance.get("source_quality") or {}
            if not quality.get("citation_ranges_enforced"):
                continue
            ranges = quality["citation_allowed_ranges"]
            start, end = e["source_start"], e["source_start"] + len(e["quote"])
            interval = next(r for r in ranges if r["start"] <= start and end <= r["end"])
            for field, width in [("context", 320), ("expanded_context", 1600)]:
                left = max(0, start - width)
                right = left + len(e[field])
                crossed |= not any(r["start"] <= left and right <= r["end"] for r in ranges)
            permitted = doc.text[interval["start"] : interval["end"]]
            assert e["quote"] in permitted
            e["context"] = e["expanded_context"] = permitted
            e["context_source_start"] = interval["start"]
            e["context_source_end"] = interval["end"]
            e["extraction_policy"] = "Only the exhaustively reviewed public source interval"
    return updated, crossed


async def run():
    base_receipt = json.loads((STORE / "sealed-release.json").read_text())
    original = load_dataset(ROOT / "data/store1016-v1-reviewed.json")
    assert digest(original) == base_receipt["dataset_sha256"]
    aliases = {sid: d for d in original.documents for sid in d.provenance["source_aliases"]}
    affected = {}
    for packet in packets():
        updated, crossed = public_only_packet(packet, aliases)
        if crossed:
            affected[packet["question_id"]] = updated
    assert len(affected) == 6
    budget = DollarBudget(STORE / "paid-budget.sqlite", 200)
    sem = asyncio.Semaphore(2)

    async def one(qid, packet):
        write(STORE / "public-context-packets" / (qid + ".json"), packet)
        async with sem:
            record = await opus_review(
                packet,
                STORE,
                budget,
                expanded=True,
                feedback={
                    "instruction": "Independent supplemental review. "
                    "For restricted source records, "
                    "the supplied context is now exactly the permitted public extraction interval. "
                    "Use only the supplied source text and original question/scope. Do not assume "
                    "prior approval. Retain any unsupported requirement or substantive limitation."
                },
            )
        result = replay_review(packet, record)
        assert result["safe_to_reuse"], (qid, result)
        write(STORE / "public-context-reviews" / (qid + ".json"), record)
        print(qid, "public-only support verified", flush=True)
        return qid, digest(record)

    reviews = dict(await asyncio.gather(*(one(q, p) for q, p in affected.items())))
    proof = {
        "all_affected_questions_verified": True,
        "rechecked_questions": len(reviews),
        "other_questions_context_within_public_limits": 1016 - len(reviews),
        "base_sealed_dataset_sha256": base_receipt["dataset_sha256"],
        "review_receipts": reviews,
        "paid_budget": budget.summary(),
        "questions_and_requirements_changed": False,
        "documents_changed": False,
    }
    assert proof["paid_budget"]["provider_statuses"] == {
        "completed": proof["paid_budget"]["paid_requests_reserved"]
    }
    assert proof["paid_budget"]["committed_including_uncertain_usd"] <= 200
    original.version = "frozen1016-archive-import-v2"
    original.provenance["public_context_verification"] = proof
    for question in original.questions:
        if question.id in reviews:
            question.review["public_context_semantic_review_sha256"] = reviews[question.id]
    destination = ROOT / "data/store1016-v2-reviewed.json"
    if destination.exists():
        raise ValueError("Public-context dataset already sealed; do not overwrite")
    destination.write_text(original.model_dump_json() + "\n")
    result = {
        **base_receipt,
        "dataset_sha256": digest(original),
        "dataset_raw_sha256": sha(destination),
        "dataset_path": str(destination),
        "public_context_verification": proof,
    }
    write(STORE / "sealed-public-context-release.json", result)
    print(
        json.dumps(
            {
                "dataset_sha256": result["dataset_sha256"],
                "paid_budget": proof["paid_budget"],
                "questions": 1016,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(run())
