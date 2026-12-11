"""Targeted private-key refinements, preserving the frozen v1 public inputs.

The task is limited to unnecessary statutory timing and exact reporter-name
requirements. It does not inspect candidate answers or their scores.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
from pathlib import Path

from agentic_documents import build, component_review
from agentic_documents.audit import audit_construction
from agentic_documents.schemas import Dataset, Question, digest, load_dataset

ROOT = build.ROOT
BASE = ROOT / "data/pilot.json"
OUT = ROOT / "data/component-final-refinements-v3"
DESTINATION = ROOT / "data/pilot-v2.json"
TARGETS = {
    "politics-060": ["f4"],
    "politics-078": ["f1", "f2", "f3"],
    "politics-120": ["F1"],
    "politics-138": ["f1", "f3"],
    "politics-141": ["f2", "f3"],
}
REFINEMENT_POLICY = """
TARGETED FINAL REFINEMENT. No candidate answers or scores are supplied.
Keep the original question and the ENTIRE visible scope exactly unchanged. Preserve
all fact IDs and every non-target fact exactly, including statements, evidence sets,
necessity reasoning and their order. Keep the original acceptable_variants entries
verbatim and append any needed clarification. Do not introduce unrelated refinements.

For politics-120/F1, the scope asks the enacted law's purpose, coverage and response/
protection mechanisms, not when it was passed or commenced. Its 2015/2016 years are
accurate supporting context but NOT minimum mandatory facts. Remove all timing from
F1's essential statement and append an explicit variant that the years as well as
exact dates may be entirely omitted. Preserve the law's substantive purpose and the
distinction between enacted provisions and earlier drafts. Do not change F2-F4.

For the other designated facts, retain the report/allegation/assessment qualifier but
do NOT require the publisher proper name or its spelling. Clear generic attribution
such as 'the cited report says' with the correct source citation preserves epistemic
status without requiring 'Human Rights Watch'/'人权观察'. Use generic attribution in
the essential statement and explicitly permit it in acceptable_variants. This does
not license unqualified assertion of contested allegations as independently proven.
Do not weaken any substantive restriction, mechanism, consequence, actor distinction,
historical timeframe or uncertainty requirement. In particular retain the 2017 and
district limits of the phone-installation report, the OIC-member/OIC distinction,
and Alston's assessment contrast. Neither numerical detail nor publisher spelling
should be newly imposed as a hidden requirement.
"""
AUTHOR_SYSTEM = component_review.AUTHOR_SYSTEM + REFINEMENT_POLICY
REVIEW_SYSTEM = (
    component_review.REVIEW_SYSTEM
    + REFINEMENT_POLICY
    + """
Independently verify that each designated refinement removes only the unnecessary
requirement while keeping the substantive qualified proposition correct. For each
target fact, return a refinement_checks entry explaining why the actual revised
guide now permits omission of statutory timing or publisher proper-name spelling.
Do not approve merely a general intention: check the actual statements, variants
and mandatory_components. All prior source, scope, translation and component-level
necessity checks remain required. Scope and non-target facts must be unchanged.
"""
)


def schema() -> dict:
    result = copy.deepcopy(component_review.review_schema())
    result["properties"]["refinement_checks"] = {
        "type": "array",
        "items": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "fact_id": {"type": "string"},
                "passed": {"type": "boolean"},
                "reason": {"type": "string"},
            },
            "required": ["fact_id", "passed", "reason"],
        },
    }
    result["required"].append("refinement_checks")
    return result


def invariant_errors(original: Question, proposed: Question) -> list[str]:
    errors = []
    if original.scope != proposed.scope:
        errors.append("The visible scope must be exactly unchanged")
    if [f.id for f in original.facts] != [f.id for f in proposed.facts]:
        errors.append("Fact IDs and order must be exactly unchanged")
    if (
        proposed.acceptable_variants[: len(original.acceptable_variants)]
        != original.acceptable_variants
    ):
        errors.append("Keep existing acceptable variants verbatim; append clarification")
    before = {f.id: f for f in original.facts}
    for fact in proposed.facts:
        if fact.id in before and fact.evidence_sets != before[fact.id].evidence_sets:
            errors.append("Evidence sets must remain exactly unchanged: " + fact.id)
        if fact.id not in TARGETS[original.id] and fact != before.get(fact.id):
            errors.append("Non-target fact changed: " + fact.id)
        if fact.id in TARGETS[original.id]:
            text = fact.statement.en + " " + fact.statement.zh
            if original.id == "politics-120":
                if "2015" in text or "2016" in text:
                    errors.append(
                        "F1 must state the purpose without mandatory adoption/effective years"
                    )
            elif "human rights watch" in text.casefold() or "人权观察" in text:
                errors.append("Use generic report attribution in target statement: " + fact.id)
    return errors


def verify_public_inputs(original: Dataset, revised: Dataset) -> list[dict]:
    from agentic_documents.environment import CONDITIONS, public_manifest

    original_questions = {q.id: q for q in original.questions}
    checks = []
    for question in revised.questions:
        for language in ("en", "zh"):
            for condition in CONDITIONS:
                old = public_manifest(
                    original, original_questions[question.id], language, condition
                )
                new = public_manifest(revised, question, language, condition)
                if old != new:
                    raise ValueError("A private-key refinement changed public inputs")
                checks.append(
                    {
                        "question_id": question.id,
                        "language": language,
                        "condition": condition,
                        "public_input_sha256": old["public_input_sha256"],
                    }
                )
    return checks


def refinement_approved(assessment: dict, question: Question) -> bool:
    checks = assessment.get("refinement_checks", [])
    return (
        component_review.approved(assessment, question)
        and len(checks) == len(TARGETS[question.id])
        and {c.get("fact_id") for c in checks} == set(TARGETS[question.id])
        and all(c.get("passed") is True and c.get("reason") for c in checks)
    )


async def revise(
    question: Question, row: dict, documents: list, out: Path, semaphore: asyncio.Semaphore
) -> dict:
    folder = out / "guides" / question.id
    destination = folder / "approved.json"
    if destination.exists():
        return build.read_json(destination)
    old_author = build.read_json(ROOT / question.provenance["author_receipt"])
    original_guide = old_author["parsed"]
    context = component_review.source_context(old_author)
    feedback = None
    async with semaphore:
        for attempt in range(3):
            payload = {
                **context,
                "output_schema": build.author_schema(),
                "previous_guide": original_guide,
                "allowed_fact_ids": TARGETS[question.id],
                "refinement_instructions": REFINEMENT_POLICY,
                "prior_review_feedback": feedback,
            }
            author_path = folder / f"author-{attempt}.json.gz"
            author = await build.call_model(
                "openai",
                build.AUTHOR_MODEL,
                AUTHOR_SYSTEM,
                payload,
                build.author_schema(),
                author_path,
            )
            guide = author.get("parsed")
            try:
                proposed = build.validate_guide(row, guide or {}, documents)
                errors = invariant_errors(question, proposed)
                if errors:
                    feedback = {"invariant_errors": errors}
                    continue
            except (ValueError, TypeError, KeyError) as exc:
                feedback = {
                    "schema_or_quote_error": str(exc)[:1000],
                    "exact_evidence_errors": build.evidence_errors(guide or {}, documents),
                }
                continue
            review_payload = {
                "original_question": context["original_question"],
                "historical_cutoff": context["historical_cutoff"],
                "guide": guide,
                "source_context": context["passages"],
                "output_schema": schema(),
                "previous_guide": original_guide,
                "allowed_fact_ids": TARGETS[question.id],
                "refinement_instructions": REFINEMENT_POLICY,
            }
            review_path = folder / f"review-{attempt}.json.gz"
            review = await build.call_model(
                "anthropic",
                build.REVIEW_MODEL,
                REVIEW_SYSTEM,
                review_payload,
                schema(),
                review_path,
            )
            assessment = review.get("parsed") or {}
            if refinement_approved(assessment, proposed):
                proposed.status = "approved"
                proposed.provenance = {
                    **question.provenance,
                    "construction_policy": component_review.POLICY,
                    "author_provider": author["provider"],
                    "author_model": author["model"],
                    "author_request_sha256": author["request_sha256"],
                    "author_response_sha256": author["raw_sha256"],
                    "author_receipt": str(author_path.relative_to(ROOT)),
                    "context_sha256": digest(context),
                    "refinement_targets": TARGETS[question.id],
                    "previous_question_sha256": digest(question),
                    "no_target_answers_or_grades_in_component_review": True,
                }
                proposed.review = {
                    **assessment,
                    "status": "approved",
                    "provider": review["provider"],
                    "model": review["model"],
                    "author_provider": author["provider"],
                    "author_model": author["model"],
                    "human_validated": False,
                    "phase": component_review.POLICY,
                    "reviewed_guide_sha256": digest(guide),
                    "source_context_sha256": digest(context["passages"]),
                    "request_sha256": review["request_sha256"],
                    "response_sha256": review["raw_sha256"],
                    "receipt": str(review_path.relative_to(ROOT)),
                    "completed_at": review["completed_at"],
                }
                result = proposed.model_dump(mode="json")
                build.write_json(destination, result)
                print(f"REFINED {question.id} attempt={attempt}", flush=True)
                return result
            feedback = assessment or {"provider_status": review.get("status")}
    result = {"id": question.id, "status": "unresolved", "last_feedback": feedback}
    build.write_json(folder / "unresolved.json", result)
    print(f"REFINEMENT-UNRESOLVED {question.id}", flush=True)
    return result


async def run(base: Path = BASE, out: Path = OUT, concurrency: int = 5) -> dict:
    from dotenv import load_dotenv

    base, out = base.resolve(), out.resolve()
    if not out.is_relative_to(ROOT) or not 1 <= concurrency <= 5:
        raise ValueError("Use an internal receipt directory and one to five concurrent requests")
    load_dotenv(build.REPO / ".env")
    dataset = load_dataset(base)
    build.write_json(
        out / "base-manifest.json",
        {
            "path": str(base.relative_to(ROOT)),
            "file_sha256": hashlib.sha256(base.read_bytes()).hexdigest(),
            "dataset_sha256": digest(dataset),
            "targets": TARGETS,
            "unchanged_question_count": len(dataset.questions) - len(TARGETS),
            "candidate_answers_seen": False,
        },
    )
    build.write_json(
        out / "component-policy.json",
        {
            "version": component_review.POLICY,
            "author_system": AUTHOR_SYSTEM,
            "review_system": REVIEW_SYSTEM,
            "schema": schema(),
            "base_dataset": str(base.relative_to(ROOT)),
            "candidate_answers_seen": False,
        },
    )
    rows = {r["id"]: r for r in build.original_questions()}
    for question in dataset.questions:
        if question.id not in TARGETS:
            build.write_json(
                out / "guides" / question.id / "approved.json", question.model_dump(mode="json")
            )
    semaphore = asyncio.Semaphore(concurrency)
    results = await asyncio.gather(
        *(
            revise(q, rows[q.id], dataset.documents, out, semaphore)
            for q in dataset.questions
            if q.id in TARGETS
        )
    )
    return {
        "targeted": len(results),
        "approved": sum(r.get("status") == "approved" for r in results),
        "unresolved": [r["id"] for r in results if r.get("status") != "approved"],
    }


def assemble(base: Path = BASE, out: Path = OUT, destination: Path = DESTINATION) -> dict:
    base, out, destination = base.resolve(), out.resolve(), destination.resolve()
    if destination == base:
        raise ValueError("The frozen v1 dataset must not be overwritten")
    dataset = load_dataset(base)
    original_bytes_sha256 = hashlib.sha256(base.read_bytes()).hexdigest()
    manifest = build.read_json(out / "base-manifest.json")
    if (
        original_bytes_sha256 != manifest["file_sha256"]
        or digest(dataset) != manifest["dataset_sha256"]
    ):
        raise ValueError("Frozen base dataset changed")
    questions = [
        Question.model_validate(build.read_json(out / "guides" / q.id / "approved.json"))
        for q in dataset.questions
    ]
    original = {q.id: q for q in dataset.questions}
    for question in questions:
        if question.id in TARGETS:
            if invariant_errors(original[question.id], question):
                raise ValueError("Targeted refinement changed an unauthorized field")
            if not refinement_approved(question.review, question):
                raise ValueError("Missing targeted refinement approval")
        elif question != original[question.id]:
            raise ValueError("Untargeted question changed")
    revised = dataset.model_copy(deep=True)
    revised.version = "agentic-documents-pilot-v2"
    revised.questions = questions
    revised.provenance = {
        **dataset.provenance,
        "construction_dir": str(out.relative_to(ROOT)),
        "previous_dataset_sha256": digest(dataset),
        "private_refinement_targets": TARGETS,
    }
    public_checks = verify_public_inputs(dataset, revised)
    revised.provenance["public_inputs_unchanged"] = True
    audit = audit_construction(revised)
    if not audit["complete"] or audit["questions"] != 40:
        raise ValueError("Final v2 native audit failed: " + str(audit))
    build.write_json(out / "release-audit.json", audit)
    build.write_json(
        out / "public-input-identity.json",
        {"checked": len(public_checks), "all_identical": True, "checks": public_checks},
    )
    build.write_json(destination, revised.model_dump(mode="json"))
    if hashlib.sha256(base.read_bytes()).hexdigest() != original_bytes_sha256:
        raise ValueError("Frozen v1 bytes changed during release")
    return {
        "version": revised.version,
        "questions": len(questions),
        "documents": len(revised.documents),
        "facts": sum(len(q.facts) for q in questions),
        "dataset_sha256": digest(revised),
        "path": str(destination),
        "v1_file_sha256": original_bytes_sha256,
        "public_inputs_unchanged": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["run", "assemble"])
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    args = parser.parse_args()
    result = (
        asyncio.run(run(args.base, args.out))
        if args.stage == "run"
        else assemble(args.base, args.out, args.destination)
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
