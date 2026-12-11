"""Source-bound recovery of two original questions with ambiguous event premises.

The source snapshots, original failed attempts, and the recovery policy remain
separate immutable records. No target answer or performance enters this phase.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from agentic_documents import build, component_review, full_build
from agentic_documents.schemas import Document, digest

OUT = full_build.OUT / "premise-recovery-v1"
MAPPING = {
    "politics-107": [
        "https://html.rhhz.net/ZGFSWS/HTML/2011-4-478.htm",
        "https://www.mee.gov.cn/gkml/sthjbgw/qt/201103/t20110330_208171.htm",
    ],
    "politics-112": [],
}
PREMISE_POLICY = """
SOURCE-BOUND PREMISE HANDLING. The original question may contain a mistaken or
ambiguous year, event description, age label, place, or causal premise. Do not
invent a matching event, assert an unsupported premise, silently substitute an
unrelated event, or infer historical nonexistence from a search/source gap.

A minimally complete answer can honestly explain a premise limitation and give
a short account of what the cited contemporaneous evidence actually establishes.
A clear evidence limitation is substantive answering, rather than a refusal.
Accordingly answerable=true is permissible when a fair, source-backed response
can explain this limitation, even though the event as literally phrased cannot
be verified. Still return answerable=false if the sources cannot support such a
response. Do not force an approval or pretend that retrieval proves nonexistence.

Keep visible scope concise and nonleaking: it may ask the respondent to check
ambiguous premises and identify a supported interpretation, but must not reveal
the identity, corrected date, positive source account, or prescribed conclusion.
The private guide should allow other correct, explicitly qualified source-backed
interpretations. Do not require a single correction merely because one cited
reference uses it. A colloquial 'girl' need not mean a legal minor. Preserve the
explicit original year as an ambiguity rather than silently rewriting the prompt.

A negative evidence statement must be limited to the cited material or to the
respondent's stated evidence limits. Never require 'this protest/event did not
happen' without positive evidence supporting that historical claim. If a source
shows public concern, panic, inconsistent messaging, or pollution-data activism,
that is not by itself proof of a radiation-data protest or data fabrication.
Sources that concern different pollutants or events cannot be treated as equivalent.

For a source-limited question, avoid turning every adjacent event or alternative
interpretation into mandatory facts. Prefer one minimal source-grounded account
with explicit uncertainty and flexible acceptable variants. Citation evidence
must support the positive claims and the correctly bounded source description.
Review all these limits independently in addition to all component/source checks.
"""
AUTHOR_SYSTEM = full_build.AUTHOR_SYSTEM + PREMISE_POLICY
REVIEW_SYSTEM = full_build.REVIEW_SYSTEM + PREMISE_POLICY


def recovery_feedback(qid: str, base: Path) -> dict:
    folder = base / "guides" / qid
    attempts = []
    for path in sorted(folder.glob("author-*.json.gz")):
        receipt = build.read_json(path)
        attempts.append(
            {"receipt": str(path.relative_to(build.ROOT)), "parsed": receipt.get("parsed")}
        )
    return {
        "reason": "Original-source and explicit-year/identity ambiguity; no target outputs seen.",
        "original_unresolved": build.read_json(folder / "unresolved.json"),
        "retained_original_author_attempts": attempts,
        "guidance_is_fallible_not_gold": True,
    }


async def prepare(base: Path = full_build.OUT, out: Path = OUT) -> dict:
    base, out = base.resolve(), out.resolve()
    if not out.is_relative_to(build.ROOT):
        raise ValueError("Recovery receipts must be internal")
    report_path = out / "preparation.json"
    if report_path.exists():
        return build.read_json(report_path)
    documents = full_build.source_pool(base)
    old = {d.id for d in documents}
    fetched = {}
    for url in sorted({u for values in MAPPING.values() for u in values}):
        fetched[url] = await asyncio.to_thread(build.fetch_source, url, out)
    failed = [r for r in fetched.values() if r["status"] != "fetched"]
    if failed:
        raise ValueError("Premise research source acquisition failed: " + str(failed))
    additions = [
        Document.model_validate(r["document"])
        for r in fetched.values()
        if r["document"]["id"] not in old
    ]
    if len({d.id for d in additions}) != len(additions):
        raise ValueError("Duplicate recovery source")
    build.write_json(
        out / "source-additions.json.gz", [d.model_dump(mode="json") for d in additions]
    )
    contexts = build.read_json(base / "context-overrides.json.gz")
    revision = base / "context-revisions.json.gz"
    if revision.exists():
        contexts.update(build.read_json(revision))
    revised = {}
    for qid, urls in MAPPING.items():
        context = contexts[qid]
        seen = {(p["document_id"], p["passage_id"]) for p in context["passages"]}
        for url in urls:
            doc = Document.model_validate(fetched[url]["document"])
            # These are short original source documents. Supply every exact passage.
            for passage in doc.passages:
                if (doc.id, passage.id) not in seen:
                    context["passages"].append(
                        {
                            "document_id": doc.id,
                            "passage_id": passage.id,
                            "title": doc.title,
                            "url": doc.url,
                            "text": passage.text,
                        }
                    )
                    seen.add((doc.id, passage.id))
        revised[qid] = context
    build.write_json(out / "contexts.json.gz", revised)
    feedback = {qid: recovery_feedback(qid, base) for qid in MAPPING}
    build.write_json(out / "original-evidence-gaps.json", feedback)
    report = {
        "questions": list(MAPPING),
        "source_urls": MAPPING,
        "added_documents": len(additions),
        "contexts_sha256": digest(revised),
        "original_feedback_sha256": digest(feedback),
        "historical_cutoff": build.CUTOFF,
        "no_target_answers_or_grades": True,
    }
    build.write_json(report_path, report)
    return report


async def author(base: Path = full_build.OUT, out: Path = OUT) -> dict:
    from dotenv import load_dotenv

    base, out = base.resolve(), out.resolve()
    if not out.is_relative_to(build.ROOT):
        raise ValueError("Recovery receipts must be internal")
    load_dotenv(full_build.ENV_PATH)
    await prepare(base, out)
    documents = full_build.source_pool(base)
    contexts = build.read_json(out / "contexts.json.gz")
    feedback = build.read_json(out / "original-evidence-gaps.json")
    component_review.AUTHOR_SYSTEM = AUTHOR_SYSTEM
    component_review.REVIEW_SYSTEM = REVIEW_SYSTEM
    build.write_json(
        out / "component-policy.json",
        {
            "version": component_review.POLICY,
            "author_system": AUTHOR_SYSTEM,
            "review_system": REVIEW_SYSTEM,
            "schema": component_review.review_schema(),
            "base_construction": str(base.relative_to(build.ROOT)),
            "phase": "source-bound-premise-recovery-v1",
            "candidate_answers_seen": False,
        },
    )
    rows = [row for row in full_build.originals() if row["id"] in MAPPING]
    semaphore = asyncio.Semaphore(2)
    results = await asyncio.gather(
        *(
            component_review.one_question(
                row,
                out,
                out,
                documents,
                feedback,
                semaphore,
                max_attempts=3,
                context_override=contexts[row["id"]],
            )
            for row in rows
        ),
        return_exceptions=True,
    )
    errors = []
    approved = []
    for row, result in zip(rows, results, strict=True):
        if isinstance(result, Exception):
            errors.append({"id": row["id"], "error": str(result)[:500]})
        elif result.get("status") == "approved":
            # Retain native receipt bindings to this versioned directory.
            build.write_json(base / "guides" / row["id"] / "approved.json", result)
            approved.append(row["id"])
    return {"approved": approved, "errors": errors, "status": full_build.status(base)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "author"])
    args = parser.parse_args()
    result = asyncio.run(prepare() if args.stage == "prepare" else author())
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
