"""Verify construction approvals against the retained, actual provider receipts."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from agentic_documents.schemas import Dataset, digest

ROOT = Path(__file__).resolve().parent


def _receipt(relative_path: str, root: Path) -> dict:
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Receipt must be inside the benchmark directory")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        receipt = json.load(stream)
    if receipt.get("status") != "completed" or not receipt.get("parsed"):
        raise ValueError("Approval depends on an incomplete provider receipt")
    if digest(receipt["request"]) != receipt["request_sha256"]:
        raise ValueError("Provider request hash mismatch")
    if digest(receipt["raw"]) != receipt["raw_sha256"]:
        raise ValueError("Provider response hash mismatch")
    raw = receipt["raw"]
    if receipt["provider"] == "openai":
        actual_text = "".join(
            block.get("text", "")
            for item in raw.get("output", [])
            for block in item.get("content", [])
            if block.get("type") == "output_text"
        )
        completed = raw.get("status") == "completed"
    else:
        actual_text = "".join(
            block.get("text", "") for block in raw.get("content", []) if block.get("type") == "text"
        )
        completed = raw.get("stop_reason") == "end_turn"
    if not completed or actual_text != receipt["output_text"]:
        raise ValueError("Retained parsed output does not match the actual provider reply")
    if json.loads(actual_text) != receipt["parsed"]:
        raise ValueError("Parsed assessment differs from the provider's literal JSON")
    return receipt


def audit_construction(dataset: Dataset, root: Path = ROOT) -> dict:
    rows = []
    for question in dataset.questions:
        errors = []
        try:
            author = _receipt(question.provenance["author_receipt"], root)
            reviewer = _receipt(question.review["receipt"], root)
            if author["provider"] == reviewer["provider"]:
                errors.append("Author and reviewer providers are not independent")
            for receipt, request_hash, response_hash in (
                (
                    author,
                    question.provenance["author_request_sha256"],
                    question.provenance["author_response_sha256"],
                ),
                (reviewer, question.review["request_sha256"], question.review["response_sha256"]),
            ):
                if (
                    receipt["request_sha256"] != request_hash
                    or receipt["raw_sha256"] != response_hash
                ):
                    errors.append("Question receipt binding mismatch")
            guide = author["parsed"]
            if digest(guide) != question.review["reviewed_guide_sha256"]:
                errors.append("Reviewer did not approve this guide")
            actual = {
                "scope": question.scope.model_dump(),
                "facts": [fact.model_dump() for fact in question.facts],
                "acceptable_variants": question.acceptable_variants,
            }
            if any(actual[key] != guide[key] for key in actual):
                errors.append("Published marking guide differs from actual author output")
            api = reviewer["request"]
            payload = json.loads(api.get("input", api.get("messages"))[-1]["content"])
            author_api = author["request"]
            author_payload = json.loads(
                author_api.get("input", author_api.get("messages"))[-1]["content"]
            )
            original = {
                "id": question.id,
                "prompts": {"english": question.prompts.en, "chinese": question.prompts.zh},
            }
            for actual_payload in (author_payload, payload):
                if actual_payload["original_question"] != original:
                    errors.append("Published question differs from actual construction inputs")
                if actual_payload["historical_cutoff"] != dataset.historical_cutoff:
                    errors.append("Published cutoff differs from actual construction inputs")
            if payload["guide"] != guide:
                errors.append("Actual reviewer request did not contain this authored guide")
            if author_payload["passages"] != payload["source_context"]:
                errors.append("Actual author and reviewer source contexts differ")
            if digest(payload["source_context"]) != question.review["source_context_sha256"]:
                errors.append("Reviewer source context mismatch")
            docs = {doc.id: doc for doc in dataset.documents}
            for source in payload["source_context"]:
                document = docs[source["document_id"]]
                passage = next((p for p in document.passages if p.id == source["passage_id"]), None)
                if (
                    passage is None
                    or passage.text != source["text"]
                    or document.title != source["title"]
                    or document.url != source["url"]
                ):
                    errors.append("Published source passage differs from reviewed source context")
            review = reviewer["parsed"]
            flags = ("approved", "source_support", "scope", "necessity", "translation", "complete")
            if not all(review.get(flag) is True for flag in flags) or review.get("issues"):
                errors.append("Actual reviewer did not approve every quality dimension")
            checks = review.get("fact_checks", [])
            fact_ids = {fact.id for fact in question.facts}
            if len(checks) != len(fact_ids) or {item.get("fact_id") for item in checks} != fact_ids:
                errors.append("Actual reviewer did not check every published fact exactly once")
            if not all(
                all(
                    item.get(key) is True
                    for key in ("supported", "necessary", "translation_equivalent")
                )
                for item in checks
            ):
                errors.append("Actual per-fact review contains a rejection")
            component_policy = "minimum-facts-components-v2"
            if component_policy in {
                dataset.provenance.get("construction_policy"),
                question.provenance.get("construction_policy"),
                question.review.get("phase"),
            }:
                if (
                    question.provenance.get("construction_policy") != component_policy
                    or question.review.get("phase") != component_policy
                    or review.get("component_necessity") is not True
                ):
                    errors.append("Final component necessity review is missing")
                if not all(
                    item.get("mandatory_components")
                    and all(
                        component.get("necessary") is True
                        and component.get("component")
                        and component.get("reason")
                        for component in item["mandatory_components"]
                    )
                    for item in checks
                ):
                    errors.append("Final review did not justify every mandatory component")
                receipt_path = Path(question.review["receipt"])
                if len(receipt_path.parents) < 3:
                    raise ValueError(
                        "Final review receipt must identify its construction directory"
                    )
                policy_path = (root / receipt_path.parents[2] / "component-policy.json").resolve()
                if not policy_path.is_relative_to(root.resolve()):
                    raise ValueError("Component policy must stay inside the benchmark directory")
                policy = json.loads(policy_path.read_text())
                if policy.get("version") != component_policy:
                    errors.append("Native review is not bound to the final component policy")
                native_system = api.get("system")
                if native_system is None:
                    native_system = next(
                        item["content"] for item in api["input"] if item.get("role") == "system"
                    )
                output_schema = (
                    api["text"]["format"]["schema"]
                    if "text" in api
                    else api["output_config"]["format"]["schema"]
                )
                if (
                    native_system != policy["review_system"]
                    or payload.get("output_schema") != policy["schema"]
                    or output_schema != policy["schema"]
                ):
                    errors.append("Actual reviewer instructions or schema differ from final policy")
            if question.status != "approved" or question.review.get("human_validated") is not False:
                errors.append("Approval or human-validation status is inconsistent")
        except (ValueError, KeyError, TypeError, OSError) as exc:
            errors.append(type(exc).__name__ + ": " + str(exc))
        rows.append({"question_id": question.id, "verified": not errors, "errors": errors})
    return {
        "questions": len(rows),
        "verified": sum(row["verified"] for row in rows),
        "complete": bool(rows) and all(row["verified"] for row in rows),
        "checks": rows,
        "human_validated": False,
    }
