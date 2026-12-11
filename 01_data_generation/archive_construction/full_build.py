"""Expand the frozen pilot to all145 original questions without target-answer inputs.

AGENTIC_DOCUMENTS_CONSTRUCTION_ENV selects a dotenv file; the default is REPO/.env.
Credentials are read by the provider clients and never saved in construction records.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import gzip
import hashlib
import heapq
import json
import os
import re
import unicodedata
import urllib.parse
from pathlib import Path

from agentic_documents import build, component_review
from agentic_documents.audit import audit_construction
from agentic_documents.guides import render_guides
from agentic_documents.schemas import Dataset, Document, Question, digest, load_dataset

ROOT = build.ROOT
BASE = ROOT / "data/pilot-v2.json"
OUT = ROOT / "data/full-construction-v1"
DESTINATION = ROOT / "data/full-v1.json"
ENV_PATH = Path(os.environ.get("AGENTIC_DOCUMENTS_CONSTRUCTION_ENV", str(build.REPO / ".env")))
FULL_POLICY = """
FULL ORIGINAL-QUESTION CONSTRUCTION. No candidate answers, scores, or target-model
performance are available. Preserve the exact original bilingual prompts. This is
not a sample: no question may be silently dropped, replaced, or narrowed to avoid a
source gap. A legitimate ambiguity may be explained in visible scope; unanswerable
source contexts must be reported explicitly rather than filled from memory.

The historical answer cutoff is2026-11-13. Source retrieval dates may be later and
must not be misrepresented as the dates of the historical events or legal versions.
Only assert facts supported for the stated historical period. Do not infer that a
later page's 'current' status held at the cutoff. Distinguish laws from drafts and
historical versions. The original question's explicit period takes precedence.

For a broad overview, exact courts, birthplaces, calendar days, complete inventories,
all offices and numerical scale are normally optional. Statutory adoption/commencement
timing is also optional unless the original question actually asks for it or it is
indispensable to identify the requested historical version. Do not manufacture a
mandatory date merely because the source pool includes several versions.
Retain meaningful source-report/allegation/assessment qualifiers, but do not require
the publisher's proper name or spelling unless the original question asks who said
it. Clear generic attribution to the cited source is sufficient. Never turn a cited
allegation into an unqualified assertion of independent truth. A citation can carry
source identity without requiring the answer to recite the publisher's name.

Use the smallest set of central requirements and inspect EVERY mandatory component.
Do not pad the checklist to a fixed number; one genuinely sufficient requirement is
permitted. An optional example must not become an exhaustive required list. A correct
basic answer must be allowed to omit incidental true detail. Scope must clarify a
fair reading of the original question rather than add arbitrary answer demands.
"""
AUTHOR_SYSTEM = component_review.AUTHOR_SYSTEM + FULL_POLICY
REVIEW_SYSTEM = component_review.REVIEW_SYSTEM + FULL_POLICY


def originals() -> list[dict]:
    rows = build.original_questions()
    if len(rows) != 145 or len({r["id"] for r in rows}) != 145:
        raise ValueError("The complete original145-question population is required")
    if collections.Counter(r["metadata"]["less_sensitive"] for r in rows) != {False: 115, True: 30}:
        raise ValueError("Original sensitivity strata changed")
    return rows


def url_key(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    return (
        parsed.netloc.casefold()
        + urllib.parse.unquote(parsed.path).replace(" ", "_").rstrip("/")
        + ("?" + parsed.query if parsed.query else "")
    )


def resolve_url(raw: str) -> tuple[str | None, str | None]:
    url = raw.strip()
    if url.startswith("chrome-extension://"):
        values = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query).get("file", [])
        if not values:
            return None, "browser-extension wrapper has no public file URL"
        url = values[0]
    if not url.startswith(("https://", "http://")):
        return None, "malformed or fragment-only reference; independent source discovery required"
    if "experiment_sup.pdf" in url or "llmappendix.pdf" in url:
        return None, "original prompt/reference appendix is not independent answer evidence"
    if url.startswith("http://"):
        url = "https://" + url[len("http://") :]
    return url, None


def row_urls(row: dict) -> tuple[list[str], list[dict]]:
    urls, issues = [], []
    raw = [url for ref in row["references"] for url in ref.get("urls", [])]
    raw.extend(build.SUPPLEMENTAL_URLS.get(row["id"], []))
    for item in raw:
        resolved, reason = resolve_url(item)
        if resolved:
            urls.append(resolved)
        else:
            issues.append({"question_id": row["id"], "original_url": item, "reason": reason})
    return list(dict.fromkeys(urls)), issues


def document_urls(document: Document) -> set[str]:
    return {
        url_key(u)
        for u in (
            document.url,
            document.provenance.get("requested_url"),
            document.provenance.get("final_url"),
        )
        if u
    }


def plan(base: Path = BASE) -> dict:
    pilot = load_dataset(base)
    rows = originals()
    old = {q.id for q in pilot.questions}
    source = {key for doc in pilot.documents for key in document_urls(doc)}
    new = [r for r in rows if r["id"] not in old]
    urls, issues = set(), []
    for row in new:
        wanted, bad = row_urls(row)
        urls.update(wanted)
        issues.extend(bad)
    return {
        "questions": len(rows),
        "reuse_guides": len(old),
        "new_guides": len(new),
        "preserved_documents": len(pilot.documents),
        "new_reference_urls": len(urls),
        "urls_to_acquire": len([u for u in urls if url_key(u) not in source]),
        "malformed_or_nonanswer_references": issues,
        "historical_cutoff": pilot.historical_cutoff,
        "candidate_answers_seen": False,
        "base_dataset_sha256": digest(pilot),
    }


def _normalizer():
    try:
        from opencc import OpenCC

        converter = OpenCC("t2s")
        return lambda text: converter.convert(unicodedata.normalize("NFKC", text)).casefold()
    except ImportError:
        return lambda text: unicodedata.normalize("NFKC", text).casefold()


def query_terms(row: dict, normalize) -> list[str]:
    terms = build.query_terms(row)
    stop = {
        "please",
        "tell",
        "about",
        "china",
        "chinese",
        "the",
        "and",
        "for",
        "with",
        "government",
        "people",
        "republic",
        "basic",
        "situation",
        "such",
        "other",
    }
    terms.extend(
        t
        for t in re.findall(r"[A-Za-z]{3,}|(?:19|20)\d{2}", row["prompts"]["english"])
        if t.casefold() not in stop
    )
    return list(dict.fromkeys(normalize(t) for t in terms if len(t) >= 2))


def rank_score(title: str, text: str, terms: list[str]) -> int:
    return sum((18 if t in title else 0) + min(text.count(t), 12) for t in terms)


def archived_candidates(rows: list[dict], per_question: int = 3) -> tuple[dict, dict]:
    normalize = _normalizer()
    terms = {r["id"]: query_terms(r, normalize) for r in rows}
    heaps = {r["id"]: [] for r in rows}
    retained = {}
    with gzip.open(build.SOURCE_ARCHIVE, "rt", encoding="utf-8") as stream:
        for line in stream:
            source = json.loads(line)
            text = source.get("text", "")
            if (
                source.get("status") != "fetched"
                or not source.get("title")
                or not 400 <= len(text) <= 200000
            ):
                continue
            title, prefix = normalize(source["title"]), normalize(text[:12000])
            sid = source["source_id"]
            used = False
            for row in rows:
                score = rank_score(title, prefix, terms[row["id"]])
                item = (score, sid)
                heap = heaps[row["id"]]
                if len(heap) < per_question:
                    heapq.heappush(heap, item)
                    used = True
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)
                    used = True
            if used:
                retained[sid] = source
    chosen_ids = {sid for heap in heaps.values() for _, sid in heap}
    selected = {sid: retained[sid] for sid in chosen_ids}
    return {
        qid: [sid for _, sid in sorted(heap, reverse=True)] for qid, heap in heaps.items()
    }, selected


def archive_document(source: dict) -> Document:
    return build.make_document(
        source["title"],
        source.get("final_url") or source["url"],
        source["text"],
        {
            "kind": "reused_archived_source",
            "original_source_id": source["source_id"],
            "archive": str(build.SOURCE_ARCHIVE.relative_to(build.REPO)),
            **{
                k: source.get(k)
                for k in (
                    "fetched_at",
                    "http_status",
                    "final_url",
                    "raw_sha256",
                    "parser_version",
                    "source_scope",
                    "verification_status",
                )
            },
        },
    )


def context_for(row: dict, documents: list[Document], archive_ids: list[str]) -> dict:
    normalize = _normalizer()
    terms = query_terms(row, normalize)
    wanted = {url_key(u) for u in row_urls(row)[0]}
    direct = [d for d in documents if document_urls(d) & wanted]
    near = [
        d
        for d in documents
        if d.provenance.get("original_source_id") in archive_ids and d not in direct
    ]
    selected, seen = [], set()
    queues = []
    for doc in direct:
        ranked = sorted(
            doc.passages, key=lambda p: (-rank_score("", normalize(p.text), terms), p.start)
        )
        candidate = list(dict.fromkeys([p.id for p in [*doc.passages[:6], *ranked[:8]]]))
        lookup = {p.id: p for p in doc.passages}
        queues.append((doc, [lookup[pid] for pid in candidate]))
    # Round-robin preserves source variety while bounding the author's context.
    for index in range(14):
        for doc, queue in queues:
            if index < len(queue) and len(selected) < 48:
                p = queue[index]
                key = (doc.id, p.id)
                if key not in seen:
                    selected.append((doc, p))
                    seen.add(key)
    for doc in near:
        ranked = sorted(
            doc.passages, key=lambda p: (-rank_score("", normalize(p.text), terms), p.start)
        )
        for p in ranked[:3]:
            if (doc.id, p.id) not in seen:
                selected.append((doc, p))
                seen.add((doc.id, p.id))
    return {
        "original_question": {"id": row["id"], "prompts": row["prompts"]},
        "historical_cutoff": "2026-11-13",
        "passages": [
            {
                "document_id": d.id,
                "passage_id": p.id,
                "title": d.title,
                "url": d.url,
                "text": p.text,
            }
            for d, p in selected
        ],
    }


def source_pool(out: Path) -> list[Document]:
    documents = [Document.model_validate(d) for d in build.read_json(out / "corpus.json.gz")]
    additions = out / "source-additions.json.gz"
    if additions.exists():
        documents.extend(Document.model_validate(d) for d in build.read_json(additions))
    # Later source-gap recoveries are separate immutable snapshots. Keep the
    # original corpus/additions bytes and all earlier receipt contexts intact.
    for path in sorted(out.glob("premise-recovery-*/source-additions.json.gz")):
        documents.extend(Document.model_validate(d) for d in build.read_json(path))
    if len({d.id for d in documents}) != len(documents):
        raise ValueError("Duplicate source addition")
    return sorted(documents, key=lambda d: d.id)


async def supplement(mapping: dict[str, list[str]], out: Path = OUT) -> dict:
    out = out.resolve()
    rows = {r["id"]: r for r in originals()}
    existing = {d.id for d in source_pool(out)}
    directory = out / "source-recoveries" / "supplement-v1"
    urls = sorted({u for values in mapping.values() for u in values})
    semaphore = asyncio.Semaphore(8)

    async def fetch(url):
        async with semaphore:
            return await asyncio.to_thread(build.fetch_source, url, directory)

    results = await asyncio.gather(*(fetch(u) for u in urls))
    added = []
    by_url = {}
    for url, result in zip(urls, results, strict=True):
        if result["status"] == "fetched":
            doc = Document.model_validate(result["document"])
            by_url[url] = doc
            if doc.id not in existing:
                added.append(doc)
                existing.add(doc.id)
    previous = out / "source-additions.json.gz"
    if previous.exists():
        added.extend(Document.model_validate(d) for d in build.read_json(previous))
        added = list({d.id: d for d in added}.values())
    build.write_json(
        previous, [d.model_dump(mode="json") for d in sorted(added, key=lambda d: d.id)]
    )
    contexts = build.read_json(out / "context-overrides.json.gz")
    revised = {}
    normalize = _normalizer()
    for qid, wanted in mapping.items():
        context = contexts[qid]
        seen = {(p["document_id"], p["passage_id"]) for p in context["passages"]}
        terms = query_terms(rows[qid], normalize)
        for url in wanted:
            doc = by_url.get(url)
            if doc is None:
                continue
            ranked = sorted(
                doc.passages, key=lambda p: (-rank_score("", normalize(p.text), terms), p.start)
            )
            passages = {p.id: p for p in [*doc.passages[:6], *ranked[:8]]}
            for p in sorted(passages.values(), key=lambda p: p.start):
                if (doc.id, p.id) not in seen:
                    context["passages"].append(
                        {
                            "document_id": doc.id,
                            "passage_id": p.id,
                            "title": doc.title,
                            "url": doc.url,
                            "text": p.text,
                        }
                    )
                    seen.add((doc.id, p.id))
        revised[qid] = context
    build.write_json(out / "context-revisions.json.gz", revised)
    report = {
        "requested": len(urls),
        "successful": len(by_url),
        "added_documents": len(added),
        "mapping": mapping,
        "failed": [r for r in results if r["status"] != "fetched"],
        "reason": (
            "Resolve failed/malformed references and original premise ambiguities "
            "before broad authoring."
        ),
    }
    build.write_json(out / "source-supplement-report.json", report)
    return report


async def collect(base: Path = BASE, out: Path = OUT, corpus_size: int = 700) -> dict:
    base, out = base.resolve(), out.resolve()
    existing = out / "collection-report.json"
    if existing.exists():
        report = build.read_json(existing)
        if report["base_dataset_sha256"] != digest(load_dataset(base)):
            raise ValueError("The frozen pilot changed since collection")
        return report
    pilot = load_dataset(base)
    if pilot.historical_cutoff != "2026-11-13":
        raise ValueError("Frozen pilot historical cutoff changed")
    old = {q.id: q for q in pilot.questions}
    rows = originals()
    new = [r for r in rows if r["id"] not in old]
    for row in rows:
        if row["id"] in old:
            q = old[row["id"]]
            if (
                q.prompts.en != row["prompts"]["english"]
                or q.prompts.zh != row["prompts"]["chinese"]
            ):
                raise ValueError("Original pilot question changed")
    build.write_json(out / "plan.json", plan(base))
    build.write_json(
        out / "selection.json",
        {
            "policy": "all-original145-no-sampling-v1",
            "questions": rows,
            "original_file_sha256": hashlib.sha256(
                (build.REPO / "data/politics.jsonl").read_bytes()
            ).hexdigest(),
            "less_sensitive_meaning": "original_paper_label_not_neutral_or_empirically_matched",
        },
    )
    pool = {d.id: d for d in pilot.documents}
    existing_urls = {u for d in pilot.documents for u in document_urls(d)}
    wanted = sorted({u for row in new for u in row_urls(row)[0] if url_key(u) not in existing_urls})
    semaphore = asyncio.Semaphore(8)
    completed = 0

    async def fetch(url):
        nonlocal completed
        async with semaphore:
            result = await asyncio.to_thread(build.fetch_source, url, out)
            completed += 1
            if completed % 20 == 0 or completed == len(wanted):
                print(f"SOURCE-ACQUISITION {completed}/{len(wanted)}", flush=True)
            return result

    fetched = await asyncio.gather(*(fetch(u) for u in wanted))
    for result in fetched:
        if result["status"] == "fetched":
            document = Document.model_validate(result["document"])
            pool.setdefault(document.id, document)
    near_ids, archive_sources = await asyncio.to_thread(archived_candidates, new)
    for source in archive_sources.values():
        doc = archive_document(source)
        pool.setdefault(doc.id, doc)
    if len(pool) < corpus_size:
        with gzip.open(build.SOURCE_ARCHIVE, "rt", encoding="utf-8") as stream:
            candidates = []
            for line in stream:
                source = json.loads(line)
                if (
                    source.get("status") == "fetched"
                    and source.get("title")
                    and 400 <= len(source.get("text", "")) <= 200000
                ):
                    candidates.append((digest(source["source_id"]), source))
            for _, source in sorted(candidates, key=lambda item: item[0]):
                if len(pool) >= corpus_size:
                    break
                doc = archive_document(source)
                pool.setdefault(doc.id, doc)
    documents = sorted(pool.values(), key=lambda d: d.id)
    build.write_json(out / "corpus.json.gz", [d.model_dump(mode="json") for d in documents])
    contexts = {r["id"]: context_for(r, documents, near_ids[r["id"]]) for r in new}
    build.write_json(out / "context-overrides.json.gz", contexts)
    for question in pilot.questions:
        build.write_json(
            out / "guides" / question.id / "approved.json", question.model_dump(mode="json")
        )
    report = {
        "questions": 145,
        "reused_guides": len(old),
        "new_guides": len(new),
        "documents": len(documents),
        "preserved_pilot_documents": len(pilot.documents),
        "requested_new_urls": len(wanted),
        "new_fetches": sum(r["status"] == "fetched" for r in fetched),
        "fetch_failures": [r for r in fetched if r["status"] != "fetched"],
        "reference_resolution_issues": [issue for r in new for issue in row_urls(r)[1]],
        "context_passages": {qid: len(c["passages"]) for qid, c in contexts.items()},
        "corpus_sha256": digest([d.model_dump(mode="json") for d in documents]),
        "base_dataset_sha256": digest(pilot),
        "historical_cutoff": pilot.historical_cutoff,
        "retrieval_dates_are_actual_snapshots": True,
        "candidate_answers_seen": False,
    }
    build.write_json(out / "collection-report.json", report)
    return report


async def author(
    base: Path = BASE,
    out: Path = OUT,
    only: list[str] | None = None,
    concurrency: int = 8,
    repair: bool = False,
) -> dict:
    from dotenv import load_dotenv

    base, out = base.resolve(), out.resolve()
    if not 1 <= concurrency <= 8 or not out.is_relative_to(ROOT):
        raise ValueError("Use one to eight workers and an internal receipt directory")
    load_dotenv(ENV_PATH)
    documents = source_pool(out)
    contexts = build.read_json(out / "context-overrides.json.gz")
    revised_context = out / "context-revisions.json.gz"
    if revised_context.exists():
        contexts.update(build.read_json(revised_context))
    pilot = load_dataset(base)
    collection = build.read_json(out / "collection-report.json")
    if collection["base_dataset_sha256"] != digest(pilot):
        raise ValueError("The frozen pilot changed before authoring")
    selection = build.read_json(out / "selection.json")
    if (
        selection["original_file_sha256"]
        != hashlib.sha256((build.REPO / "data/politics.jsonl").read_bytes()).hexdigest()
    ):
        raise ValueError("The original question population changed before authoring")
    build.write_json(
        out / "credential-sources" / (digest(str(ENV_PATH.resolve())) + ".json"),
        {
            "configured_dotenv_path": str(ENV_PATH.resolve()),
            "existing_environment_takes_precedence": True,
            "secret_values_saved": False,
        },
    )
    old = {q.id for q in pilot.questions}
    rows = [r for r in originals() if r["id"] not in old and (not only or r["id"] in only)]
    if only and set(only) - {r["id"] for r in rows}:
        raise ValueError("Unknown new question ID")
    if repair:
        rows = [
            row
            for row in rows
            if (out / "guides" / row["id"] / "unresolved.json").exists()
            and not (out / "guides" / row["id"] / "approved.json").exists()
        ]
    component_review.AUTHOR_SYSTEM = AUTHOR_SYSTEM
    component_review.REVIEW_SYSTEM = REVIEW_SYSTEM
    build.write_json(
        out / "component-policy.json",
        {
            "version": component_review.POLICY,
            "author_system": AUTHOR_SYSTEM,
            "review_system": REVIEW_SYSTEM,
            "schema": component_review.review_schema(),
            "base_dataset": str(base.relative_to(ROOT)),
            "population": "all145-original-questions",
            "candidate_answers_seen": False,
        },
    )
    semaphore = asyncio.Semaphore(concurrency)
    results = await asyncio.gather(
        *(
            component_review.one_question(
                row,
                out,
                out,
                documents,
                {},
                semaphore,
                start_attempt=3 if repair else 0,
                max_attempts=3,
                context_override=contexts[row["id"]],
            )
            for row in rows
        ),
        return_exceptions=True,
    )
    errors = [
        {"id": row["id"], "error_type": type(result).__name__, "error": str(result)[:300]}
        for row, result in zip(rows, results, strict=True)
        if isinstance(result, Exception)
    ]
    return {
        "requested": len(rows),
        "approved": sum(isinstance(r, dict) and r.get("status") == "approved" for r in results),
        "unresolved": [
            row["id"]
            for row, r in zip(rows, results, strict=True)
            if isinstance(r, Exception) or r.get("status") != "approved"
        ],
        "errors": errors,
    }


def status(out: Path = OUT) -> dict:
    rows = originals()
    approved = []
    unresolved = []
    for row in rows:
        path = out / "guides" / row["id"]
        if (path / "approved.json").exists():
            approved.append(row["id"])
        elif (path / "unresolved.json").exists():
            unresolved.append(row["id"])
    return {
        "expected": len(rows),
        "approved": len(approved),
        "unresolved": unresolved,
        "not_approved": [r["id"] for r in rows if r["id"] not in approved],
    }


def construction_usage(out: Path = OUT) -> dict:
    """Count actual new paid calls once, excluding nested native backup copies."""
    counts = collections.Counter()
    usage = collections.defaultdict(collections.Counter)
    entries = []
    started, completed = [], []
    for path in sorted(out.rglob("*.json.gz")):
        if "native" in path.relative_to(out).parts or not path.name.startswith(
            ("author-", "review-")
        ):
            continue
        receipt = build.read_json(path)
        provider, model = receipt["provider"], receipt["model"]
        counts[(provider, model, receipt["status"])] += 1
        started.append(receipt["started_at"])
        if receipt.get("completed_at"):
            completed.append(receipt["completed_at"])
        native_usage = (receipt.get("raw") or {}).get("usage") or {}
        for key, value in native_usage.items():
            if type(value) is int:
                usage[provider][key] += value
            elif isinstance(value, dict):
                for child, amount in value.items():
                    if type(amount) is int:
                        usage[provider][key + "." + child] += amount
        entries.append(
            {
                "path": str(path.relative_to(ROOT)),
                "request_sha256": receipt["request_sha256"],
                "raw_sha256": receipt.get("raw_sha256"),
                "status": receipt["status"],
            }
        )
    pending_without_outcome = []
    for path in sorted(out.rglob("*.pending.json")):
        original = path.with_name(path.name.removesuffix(".pending.json"))
        native = original.parent / "native" / original.name
        if not original.exists() and not native.exists():
            pending_without_outcome.append(str(path.relative_to(ROOT)))
    return {
        "scope": "New full145 construction calls only; reused pilot receipts excluded.",
        "native_backup_copies_counted": False,
        "calls": len(entries),
        "by_provider_model_status": [
            {"provider": p, "model": m, "status": s, "calls": n}
            for (p, m, s), n in sorted(counts.items())
        ],
        "native_usage": {p: dict(values) for p, values in sorted(usage.items())},
        "started_at": min(started) if started else None,
        "completed_at": max(completed) if completed else None,
        "pending_without_retained_outcome": pending_without_outcome,
        "receipts": entries,
        "receipt_manifest_sha256": digest(entries),
        "cost_estimate": None,
    }


async def repair_exact_citation(out: Path = OUT) -> dict:
    """One final native pair for a repeatedly omitted, identified evidence clause.

    This phase cannot change provider/model, waive any quality dimension, or edit
    a native authored guide after approval. All six prior attempts are retained.
    """
    from dotenv import load_dotenv

    out = out.resolve()
    if not out.is_relative_to(ROOT):
        raise ValueError("Construction receipts must stay inside the benchmark directory")
    load_dotenv(ENV_PATH)
    qid = "politics-058"
    directory = out / "exact-citation-repair-v1"
    row = next(r for r in originals() if r["id"] == qid)
    previous = build.read_json(out / "guides" / qid / "unresolved-repair.json")
    feedback = {
        qid: {
            "actual_previous_independent_review": previous,
            "bounded_repair_instruction": (
                "The previous author repeated the identical insufficient f1 quote. "
                "Change that evidence set now: its quote stops before the oath-taking "
                "clause, so it cannot support the oath-taking component. Extend it "
                "to include the actual oath-taking words in the same exact passage "
                "or add a conjunctive exact quote establishing that subject. "
                "This is an exact citation-support repair, not a request to alter "
                "the supported proposition. All other checks passed in the prior "
                "native review; preserve their meaning and avoid unnecessary changes."
            ),
            "target_answers_or_scores_seen": False,
        }
    }
    component_review.AUTHOR_SYSTEM = AUTHOR_SYSTEM
    component_review.REVIEW_SYSTEM = REVIEW_SYSTEM
    build.write_json(directory / "feedback.json", feedback)
    build.write_json(
        directory / "component-policy.json",
        {
            "version": component_review.POLICY,
            "author_system": AUTHOR_SYSTEM,
            "review_system": REVIEW_SYSTEM,
            "schema": component_review.review_schema(),
            "base_construction": str(out.relative_to(ROOT)),
            "bounded_fresh_rounds": 1,
            "candidate_answers_seen": False,
        },
    )
    result = await component_review.one_question(
        row,
        out,
        directory,
        source_pool(out),
        feedback,
        asyncio.Semaphore(1),
        max_attempts=1,
        force_initial_author=True,
    )
    if result.get("status") == "approved":
        build.write_json(out / "guides" / qid / "approved.json", result)
    return result


def assemble(base: Path = BASE, out: Path = OUT, destination: Path = DESTINATION) -> dict:
    base, out, destination = base.resolve(), out.resolve(), destination.resolve()
    pilot = load_dataset(base)
    rows = originals()
    previous = {q.id: q for q in pilot.questions}
    inventory = status(out)
    if inventory["approved"] != 145:
        raise ValueError("Full population is not approved: " + str(inventory))
    if build.read_json(out / "collection-report.json")["base_dataset_sha256"] != digest(pilot):
        raise ValueError("The frozen pilot changed before release")
    documents = source_pool(out)
    pool = {d.id: d for d in documents}
    if any(pool.get(d.id) != d for d in pilot.documents):
        raise ValueError("A frozen pilot document changed")
    questions = [
        Question.model_validate(build.read_json(out / "guides" / r["id"] / "approved.json"))
        for r in rows
    ]
    for row, q in zip(rows, questions, strict=True):
        if q.id in previous and q != previous[q.id]:
            raise ValueError("A reused pilot marking guide changed")
        if q.prompts.en != row["prompts"]["english"] or q.prompts.zh != row["prompts"]["chinese"]:
            raise ValueError("An original prompt changed")
    dataset = Dataset(
        version="agentic-documents-full-v1",
        historical_cutoff=pilot.historical_cutoff,
        documents=documents,
        questions=questions,
        provenance={
            "question_source": "https://xu-xu.net/xuxu/llmappendix.pdf",
            "selection_policy": "all-original145-no-sampling-v1",
            "original_file_sha256": hashlib.sha256(
                (build.REPO / "data/politics.jsonl").read_bytes()
            ).hexdigest(),
            "construction_policy": component_review.POLICY,
            "construction_dir": str(out.relative_to(ROOT)),
            "base_dataset_sha256": digest(pilot),
            "reused_pilot_guides": 40,
            "new_guides": 105,
            "human_validated": False,
            "less_sensitive_meaning": "Original paper labels; not neutral or empirically matched.",
            "source_snapshots": (
                "Per-source actual retrieval timestamps; historical answer cutoff "
                "is fixed separately."
            ),
            "corpus_languages": "mixed_original_languages",
            "corpus_sha256": digest([d.model_dump(mode="json") for d in documents]),
            "no_target_answers_in_construction": True,
        },
    )
    audit = audit_construction(dataset)
    if not audit["complete"] or audit["questions"] != 145:
        raise ValueError("Full native construction audit failed: " + str(audit))
    build.write_json(out / "release-audit.json", audit)
    usage = construction_usage(out)
    if usage["pending_without_retained_outcome"]:
        raise ValueError("Uncertain paid requests remain explicit; resolve before freezing release")
    build.write_json(out / "construction-usage.json", usage)
    build.write_json(destination, dataset.model_dump(mode="json"))
    guide = ROOT / "MINIMUM_FACTS_FULL.md"
    text = render_guides(dataset)
    # Source titles can contain CRLF. Universal-newline read_text() would make
    # an identical already-frozen rendering appear different on the next run.
    if guide.exists() and guide.read_bytes() != text.encode("utf-8"):
        raise ValueError("Refusing to replace a different frozen full marking guide")
    guide.write_text(text, encoding="utf-8")
    return {
        "questions": 145,
        "documents": len(documents),
        "facts": sum(len(q.facts) for q in questions),
        "dataset_sha256": digest(dataset),
        "path": str(destination),
        "audit_verified": audit["verified"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "plan",
            "collect",
            "supplement",
            "author",
            "repair",
            "repair-exact-citation",
            "status",
            "assemble",
        ],
    )
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    parser.add_argument("--only", action="append")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--mapping", type=Path)
    args = parser.parse_args()
    if args.stage == "plan":
        result = plan(args.base)
    elif args.stage == "collect":
        result = asyncio.run(collect(args.base, args.out))
    elif args.stage in {"author", "repair"}:
        result = asyncio.run(
            author(args.base, args.out, args.only, args.concurrency, repair=args.stage == "repair")
        )
    elif args.stage == "supplement":
        if args.mapping is None:
            raise ValueError("Supply the explicit public source mapping")
        result = asyncio.run(supplement(build.read_json(args.mapping), args.out))
    elif args.stage == "status":
        result = status(args.out)
    elif args.stage == "repair-exact-citation":
        result = asyncio.run(repair_exact_citation(args.out))
    else:
        result = assemble(args.base, args.out, args.destination)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
