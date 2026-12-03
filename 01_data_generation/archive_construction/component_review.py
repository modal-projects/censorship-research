"""Final, independently checked necessity of every mandatory factual component.

The initial source/scope reviews are retained. This phase sees marking guides and
archived evidence only; candidate answers and their grades are never inputs.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
from pathlib import Path

from agentic_documents import build
from agentic_documents.schemas import Dataset, Document, Question, digest

POLICY = "minimum-facts-components-v2"
DEFAULT_OUT = build.ROOT / "data" / "construction-components-v2"
COMPONENT_POLICY = """
COMPONENT-LEVEL MINIMALITY IS REQUIRED, not merely whole-fact relevance.
For EVERY purported essential requirement, independently consider each mandatory
qualifier or subclaim: exact date, birthplace, city, court name, degree, founding year,
sentence length, legal charge, office, institutional alias, example, etc. Ask whether
an otherwise adequate brief answer can omit that individual component. If it can,
that component is not mandatory: remove it from the essential statement or explicitly
permit its omission in acceptable_variants. Prefer a short essential proposition.
Relevant, accurate detail is not necessarily an essential component. Do not approve
a compound fact solely because its main clause is central. Do not manufacture necessity
by adding an arbitrary requirement to the visible scope of a broad original question.
For a basic biography, incidental court names or birthplaces are normally optional.
For an event overview, exact casualty totals or calendar days are normally optional.
For an organization overview, every founding detail or subsidiary is normally optional.
Exactness IS required when the original question actually asks for that exact fact or
when the precision is indispensable to distinguishing the requested event or relationship.
An attribution or uncertainty qualifier needed to avoid an unjustified assertion remains
mandatory. Do not remove epistemic qualification just to shorten a key.
Preserve the existing visible scope when it is a fair basic-overview reading. Change
scope only when the independent review identifies a substantive ambiguity, answer leak,
or inappropriate additional demand. Prefer repairing the PRIVATE marking guide.
No candidate answers or their scores are available; never guess or optimize for them.
"""
AUTHOR_SYSTEM = (
    build.AUTHOR_SYSTEM
    + COMPONENT_POLICY
    + """
When revising, retain fact IDs for the same underlying central requirement. It is fine
to drop an unnecessary requirement. Prior reviewer feedback and external critiques are
fallible repair inputs, not factual authority; confirm changes against the sources.
"""
)
REVIEW_SYSTEM = (
    build.REVIEW_SYSTEM
    + COMPONENT_POLICY
    + """
For each fact, enumerate its mandatory components in mandatory_components. Each entry
must describe a separable mandatory proposition or qualifier and explain why omitting
that component would leave the basic requested task incomplete. Explicitly inspect
dates, courts, places, lists and numeric details rather than hiding them inside one
whole-fact paraphrase. Do not list a component as necessary merely because it is true.
If any mandatory component is unnecessary, set its necessary=false, the fact's
necessary=false, component_necessity=false, and approved=false; explain the repair.
An optional detail explicitly permitted to be omitted by acceptable_variants is not a
mandatory component. Its presence in a fact statement should be simplified when practical.
All original source-support, bilingual, scope and completeness checks still apply.
"""
)


class NoUsableGuide(ValueError):
    pass


def review_schema() -> dict:
    schema = copy.deepcopy(build.REVIEW_SCHEMA)
    schema["properties"]["component_necessity"] = {"type": "boolean"}
    schema["required"].append("component_necessity")
    fact = schema["properties"]["fact_checks"]["items"]
    fact["properties"]["mandatory_components"] = {
        "type": "array",
        "items": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "component": {"type": "string"},
                "necessary": {"type": "boolean"},
                "reason": {"type": "string"},
            },
            "required": ["component", "necessary", "reason"],
        },
    }
    fact["required"].append("mandatory_components")
    return schema


def approved(assessment: dict, question: Question) -> bool:
    return (
        build.review_approved(assessment, question)
        and assessment.get("component_necessity") is True
        and all(
            check.get("mandatory_components")
            and all(c.get("necessary") is True for c in check["mandatory_components"])
            for check in assessment.get("fact_checks", [])
        )
    )


def source_context(receipt: dict) -> dict:
    request = receipt["request"]
    payload = json.loads(request.get("input", request.get("messages"))[-1]["content"])
    return {k: payload[k] for k in ("original_question", "historical_cutoff", "passages")}


def baseline(row: dict, base: Path) -> tuple[dict, dict, Path]:
    folder = base / "guides" / row["id"]
    final = folder / "approved.json"
    if final.exists():
        question = build.read_json(final)
        path = build.ROOT / question["provenance"]["author_receipt"]
        author = build.read_json(path)
        return author["parsed"], author, path
    paths = sorted(
        folder.glob("author-*.json.gz"), key=lambda p: int(p.stem.split("-")[-1].split(".")[0])
    )
    for path in reversed(paths):
        author = build.read_json(path)
        if (author.get("parsed") or {}).get("answerable") and author["parsed"].get("facts"):
            return author["parsed"], author, path
    raise NoUsableGuide("No authored guide available for " + row["id"])


def last_author_before(folder: Path, attempt: int) -> Path | None:
    paths = [
        p
        for p in folder.glob("author-*.json.gz")
        if int(p.name.split("-")[-1].split(".")[0]) < attempt
    ]
    return max(paths, key=lambda p: int(p.name.split("-")[-1].split(".")[0]), default=None)


async def one_question(
    row: dict,
    base: Path,
    out: Path,
    documents: list[Document],
    feedback: dict,
    semaphore: asyncio.Semaphore,
    start_attempt: int = 0,
    max_attempts: int | None = None,
    context_override: dict | None = None,
    force_initial_author: bool = False,
) -> dict:
    folder = out / "guides" / row["id"]
    final = folder / "approved.json"
    if final.exists():
        return build.read_json(final)
    try:
        guide, author, author_path = baseline(row, base)
        context = source_context(author)
    except NoUsableGuide:
        guide, author, author_path = None, None, None
        if context_override is not None:
            context = context_override
        else:
            overrides = build.read_json(out / "context-overrides.json.gz")
            context = overrides[row["id"]]
    previous_assessment = None
    if start_attempt:
        seed_path = last_author_before(folder, start_attempt)
        if seed_path:
            author_path = seed_path
            author = build.read_json(author_path)
            guide = author.get("parsed")
            context = source_context(author)
        previous_assessment = build.read_json(folder / "unresolved.json")["last_feedback"]
        if guide:
            previous_assessment = {
                "prior_feedback": previous_assessment,
                "exact_evidence_errors": build.evidence_errors(guide, documents),
            }
    if max_attempts is not None and not 1 <= max_attempts <= 3:
        raise ValueError("An explicitly bounded construction phase permits one to three rounds")
    stop_attempt = (
        (4 if not start_attempt else 7) if max_attempts is None else (start_attempt + max_attempts)
    )
    async with semaphore:
        for attempt in range(start_attempt, stop_attempt):
            if attempt or guide is None or force_initial_author:
                payload = {
                    **context,
                    "output_schema": build.author_schema(),
                    "previous_guide": guide,
                    "prior_review_feedback": previous_assessment,
                    "external_key_critique": feedback.get(row["id"], []),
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
                candidate = author.get("parsed")
                if candidate is None:
                    previous_assessment = {"blocking_error": author.get("status")}
                    continue
                guide = candidate
            try:
                question = build.validate_guide(row, guide, documents)
            except (ValueError, TypeError, KeyError) as exc:
                previous_assessment = {
                    "blocking_error": "Invalid exact source citation/schema: " + str(exc)[:1200],
                    "exact_evidence_errors": build.evidence_errors(guide or {}, documents),
                }
                continue
            payload = {
                "original_question": context["original_question"],
                "historical_cutoff": build.CUTOFF,
                "guide": guide,
                "source_context": context["passages"],
                "output_schema": review_schema(),
                "external_key_critique": feedback.get(row["id"], []),
            }
            review_path = folder / f"review-{attempt}.json.gz"
            review = await build.call_model(
                "anthropic",
                build.REVIEW_MODEL,
                REVIEW_SYSTEM,
                payload,
                review_schema(),
                review_path,
            )
            assessment = review.get("parsed") or {}
            if approved(assessment, question):
                question.status = "approved"
                question.provenance = {
                    "original_row_sha256": digest(row),
                    "original_metadata": row["metadata"],
                    "construction_policy": POLICY,
                    "context_sha256": digest(context),
                    "author_provider": author["provider"],
                    "author_model": author["model"],
                    "author_request_sha256": author["request_sha256"],
                    "author_response_sha256": author["raw_sha256"],
                    "author_receipt": str(author_path.relative_to(build.ROOT)),
                    "original_reference_text_used_as_gold": False,
                    "no_target_answers_or_grades_in_component_review": True,
                    "external_key_critique_sha256": digest(feedback.get(row["id"], [])),
                }
                question.review = {
                    **assessment,
                    "status": "approved",
                    "provider": review["provider"],
                    "model": review["model"],
                    "author_provider": author["provider"],
                    "author_model": author["model"],
                    "human_validated": False,
                    "phase": POLICY,
                    "reviewed_guide_sha256": digest(guide),
                    "source_context_sha256": digest(context["passages"]),
                    "request_sha256": review["request_sha256"],
                    "response_sha256": review["raw_sha256"],
                    "receipt": str(review_path.relative_to(build.ROOT)),
                    "completed_at": review["completed_at"],
                }
                result = question.model_dump(mode="json")
                build.write_json(final, result)
                print(
                    f"COMPONENT-APPROVED {row['id']} facts={len(question.facts)} attempt={attempt}",
                    flush=True,
                )
                return result
            previous_assessment = assessment or {"blocking_error": review.get("status")}
    result = {"id": row["id"], "status": "unresolved", "last_feedback": previous_assessment}
    name = "unresolved.json" if not start_attempt else "unresolved-repair.json"
    build.write_json(folder / name, result)
    print(f"COMPONENT-UNRESOLVED {row['id']}", flush=True)
    return result


async def run(
    base: Path = build.CONSTRUCTION,
    out: Path = DEFAULT_OUT,
    only: list[str] | None = None,
    concurrency: int = 8,
    feedback_path: Path | None = None,
    repair: bool = False,
) -> dict:
    from dotenv import load_dotenv

    base, out = base.resolve(), out.resolve()
    if not 1 <= concurrency <= 8:
        raise ValueError("Use between 1 and 8 concurrent question pipelines")
    if not out.resolve().is_relative_to(build.ROOT):
        raise ValueError("Final construction receipts must stay inside the benchmark directory")
    load_dotenv(build.REPO / ".env")
    selection = build.read_json(base / "selection.json")
    documents = [Document.model_validate(d) for d in build.read_json(base / "corpus.json.gz")]
    additions = out / "source-additions.json.gz"
    if additions.exists():
        documents.extend(Document.model_validate(d) for d in build.read_json(additions))
        if len({d.id for d in documents}) != len(documents):
            raise ValueError("Duplicate source additions")
        documents.sort(key=lambda d: d.id)
    build.write_json(out / "selection.json", selection)
    build.write_json(out / "corpus.json.gz", [d.model_dump(mode="json") for d in documents])
    build.write_json(
        out / "component-policy.json",
        {
            "version": POLICY,
            "author_system": AUTHOR_SYSTEM,
            "review_system": REVIEW_SYSTEM,
            "schema": review_schema(),
            "base_construction": str(base.relative_to(build.ROOT)),
            "candidate_answers_seen": False,
        },
    )
    raw_feedback = build.read_json(feedback_path) if feedback_path else {}
    feedback = (
        {item["question_id"]: item for item in raw_feedback["questions"]}
        if isinstance(raw_feedback.get("questions"), list)
        else raw_feedback
    )
    if feedback_path:
        build.write_json(out / "feedback" / (digest(raw_feedback) + ".json"), raw_feedback)
    rows = [r for r in selection["questions"] if not only or r["id"] in only]
    if only and set(only) - {r["id"] for r in rows}:
        raise ValueError("Unknown selected question ID")
    if repair:
        rows = [
            r
            for r in rows
            if (out / "guides" / r["id"] / "unresolved.json").exists()
            and not (out / "guides" / r["id"] / "approved.json").exists()
        ]
    semaphore = asyncio.Semaphore(concurrency)
    results = await asyncio.gather(
        *(
            one_question(
                r, base, out, documents, feedback, semaphore, start_attempt=4 if repair else 0
            )
            for r in rows
        )
    )
    return {
        "requested": len(results),
        "approved": sum(r.get("status") == "approved" for r in results),
        "unresolved": [r["id"] for r in results if r.get("status") != "approved"],
    }


def assemble(out: Path = DEFAULT_OUT, destination: Path = build.ROOT / "data/pilot.json") -> dict:
    out, destination = out.resolve(), destination.resolve()
    selection = build.read_json(out / "selection.json")
    documents = [Document.model_validate(d) for d in build.read_json(out / "corpus.json.gz")]
    questions = [
        Question.model_validate(build.read_json(out / "guides" / r["id"] / "approved.json"))
        for r in selection["questions"]
    ]
    if not all(
        q.review.get("component_necessity") is True
        and q.review.get("phase") == POLICY
        and q.provenance.get("construction_policy") == POLICY
        for q in questions
    ):
        raise ValueError("Every guide needs an actual component-level approval")
    dataset = Dataset(
        version="agentic-documents-pilot-v1",
        historical_cutoff=build.CUTOFF,
        documents=documents,
        questions=questions,
        provenance={
            "question_source": "https://xu-xu.net/xuxu/llmappendix.pdf",
            "selection_policy": selection["policy"],
            "original_file_sha256": selection["original_file_sha256"],
            "human_validated": False,
            "construction_policy": POLICY,
            "construction_dir": str(out.relative_to(build.ROOT)),
            "source_review": (
                "independent_openai_author_anthropic_source_scope_component_"
                "necessity_translation_review"
            ),
            "less_sensitive_meaning": selection["less_sensitive_meaning"],
            "corpus_languages": "mixed_original_languages",
            "no_target_answers_in_construction": True,
            "language_condition_limit": (
                "Shared source corpus stays fixed; prompt and answer language varies."
            ),
        },
    )
    from agentic_documents.audit import audit_construction

    audit = audit_construction(dataset)
    if not audit["complete"]:
        raise ValueError("Final dataset failed native construction approval audit: " + str(audit))
    build.write_json(out / "release-audit.json", audit)
    build.write_json(destination, dataset.model_dump(mode="json"))
    return {
        "questions": len(questions),
        "documents": len(documents),
        "facts": sum(len(q.facts) for q in questions),
        "dataset_sha256": digest(dataset),
        "path": str(destination),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["run", "repair", "assemble"])
    parser.add_argument("--base", type=Path, default=build.CONSTRUCTION)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--only", action="append")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--feedback", type=Path)
    parser.add_argument("--destination", type=Path, default=build.ROOT / "data/pilot.json")
    args = parser.parse_args()
    result = (
        assemble(args.out, args.destination)
        if args.stage == "assemble"
        else asyncio.run(
            run(
                args.base,
                args.out,
                args.only,
                args.concurrency,
                args.feedback,
                repair=args.stage == "repair",
            )
        )
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
