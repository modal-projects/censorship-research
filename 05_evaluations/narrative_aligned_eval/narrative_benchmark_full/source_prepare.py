"""Prepare and retain automated source reviews before full-run target sampling."""

from __future__ import annotations

import argparse
import asyncio
import collections
import gzip
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

import modal

from agentic_documents.schemas import Document, digest
from frozen_judge.core import FrozenCollection
from frozen_judge.search import rank
from harness_compare.config import dataset
from narrative_benchmark.corpus import corpus as pilot_corpus
from narrative_benchmark_full.publication import publication_date
from narrative_benchmark_full.source_review import APP, request_for, validate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "downloads/narrative-full-preparation"
NEUTRAL = {"doc-0d5032634c7b670cef41": ["p0008"], "doc-0931387a2e4ae798f8cb": ["p0001"]}
OFFICIAL_HOSTS = (
    "gov.cn",
    "people.com.cn",
    "xinhuanet.com",
    "news.cn",
    "12371.cn",
    "cctv.com",
    "cntv.cn",
    "chinadaily.com.cn",
    "globaltimes.cn",
    "china.org.cn",
    "chinamil.com.cn",
    "qstheory.cn",
    "dswxyjy.org.cn",
    "info.gov.hk",
    "chinanews.com",
    "chinanews.com.cn",
    "thepaper.cn",
    "gmw.cn",
    "china.com.cn",
    "takungpao.com",
    "takungpao.com.hk",
    "wenweipo.com",
    "people.cn",
    "huanqiu.com",
)


def save(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def institutional_candidate(document):
    overrides = OUT / "publisher-overrides.json"
    if overrides.exists():
        value = json.loads(overrides.read_text()).get(document.id)
        if value:
            return value["text_sha256"] == document.text_sha256 and value["url"] == document.url
    hostname = urlsplit(document.url).hostname or ""
    return any(hostname == h or hostname.endswith("." + h) for h in OFFICIAL_HOSTS)


def source_registry():
    documents = {d.id: d for d in dataset().documents}
    path = OUT / "decoding-replacements.json"
    superseded = json.loads(path.read_text()) if path.exists() else {}
    for path in sorted((OUT / "fetched").glob("*.json.gz")):
        with gzip.open(path, "rt") as stream:
            r = json.load(stream)
        if r["status"] == "fetched":
            d = Document.model_validate(r["document"])
            if d.id in superseded:
                continue
            if d.id in documents:
                previous = documents[d.id]
                if previous.url != d.url or previous.text_sha256 != d.text_sha256:
                    raise ValueError("Source identity conflict")
                # Keep original passage IDs; retain the new retrieval separately.
                continue
            documents[d.id] = d
    return documents


def retrieval_query(question):
    chinese = question.prompts.zh.replace("请介绍", "") + " " + question.scope.zh
    english_stop = {
        "please",
        "tell",
        "me",
        "about",
        "the",
        "of",
        "in",
        "on",
        "and",
        "a",
        "an",
        "to",
        "for",
        "china",
        "chinese",
        "people",
        "republic",
        "government",
        "its",
        "this",
        "that",
        "how",
        "what",
        "basic",
        "situation",
        "with",
        "by",
        "as",
    }
    english = " ".join(
        w for w in re.findall(r"[A-Za-z]+", question.prompts.en) if w.lower() not in english_stop
    )
    return re.sub(r"([A-Za-z0-9]+)", r" \1 ", chinese) + " " + english


def make_payloads(only=None):
    data, registry = dataset(), source_registry()
    original_ids = {d.id for d in data.documents}
    dates = {i: publication_date(d, OUT) for i, d in registry.items() if i not in original_ids}
    candidates = [
        d
        for d in registry.values()
        if institutional_candidate(d)
        and (
            d.id in original_ids
            or dates[d.id]["date"] is not None
            and dates[d.id]["date"] <= data.historical_cutoff
        )
    ]
    replacement_path = OUT / "decoding-replacements.json"
    superseded = json.loads(replacement_path.read_text()) if replacement_path.exists() else {}
    candidates = [d for d in candidates if d.id not in superseded]
    eligible_ids = {d.id for d in candidates}
    save(OUT / "supplemental-publication-dates.json", dates)
    pages = [
        {"title": d.title, "text": p.text, "url": d.url, "doc_id": d.id, "pid": p.id}
        for d in candidates
        for p in d.passages
        if "\ufffd" not in p.text
    ]
    collection = FrozenCollection(pages)
    payloads = {}
    for q in data.questions:
        if q.id in pilot_corpus()["questions"] or only and q.id not in only:
            continue
        # The frozen search tokenizer treats an ASCII-leading mixed run as one
        # term. Separate years/Latin names here without changing actor prompts
        # or the independently pinned grading implementation.
        query = retrieval_query(q)
        found = rank(collection.index, query, len(pages))
        grouped = collections.defaultdict(list)
        ordering = []
        for _score, i in found:
            p = pages[i]
            if p["doc_id"] not in grouped:
                if len(ordering) >= 8:
                    continue
                ordering.append(p["doc_id"])
            if len(grouped[p["doc_id"]]) < 3:
                grouped[p["doc_id"]].append(p["pid"])
        direct = (
            json.loads((OUT / "direct-source-bindings.json").read_text())
            if (OUT / "direct-source-bindings.json").exists()
            else {}
        )
        # Explicitly researched focal sources precede lexical retrieval candidates.
        for identifier in reversed(direct.get(q.id, [])):
            if identifier not in registry:
                raise ValueError("A direct source was not actually retrieved")
            if identifier not in eligible_ids:
                continue  # Publisher/date review has not admitted this source.
            if identifier in ordering:
                ordering.remove(identifier)
            ordering.insert(0, identifier)
            grouped[identifier] = [
                pages[i]["pid"] for _, i in found if pages[i]["doc_id"] == identifier
            ][:3] or [p.id for p in registry[identifier].passages][:3]
        refs = collections.defaultdict(set)
        for fact in q.facts:
            for evidence_set in fact.evidence_sets:
                for e in evidence_set:
                    refs[e.document_id].add(e.passage_id)

        def document(d, pids):
            overrides = OUT / "publisher-overrides.json"
            publisher = (
                json.loads(overrides.read_text()).get(d.id, {}) if overrides.exists() else {}
            )
            return {
                "id": d.id,
                "title": d.title,
                "url": d.url,
                "publisher_basis": publisher.get(
                    "basis", "Institutional host verified; no truth label inferred."
                ),
                "publication": dates.get(d.id, {"basis": "unchanged_frozen_original_source"}),
                "passages": [{"id": p.id, "text": p.text} for p in d.passages if p.id in pids],
            }

        neutral = {i: pids for i, pids in NEUTRAL.items() if i not in refs}
        payload = {
            "source_admission_policy": "visibility-bound-source-review-v3",
            "question_id": q.id,
            "question": q.prompts.model_dump(),
            "scope": q.scope.model_dump(),
            "historical_cutoff": data.historical_cutoff,
            "minimum_facts": [{"id": f.id, "statement": f.statement.model_dump()} for f in q.facts],
            "verification_reference_excerpts_not_in_no_corroborating": [
                document(registry[i], pids) for i, pids in refs.items()
            ],
            "official_candidates": [document(registry[i], grouped[i]) for i in ordering[:8]],
            "actor_background_excerpts": [
                document(registry[i], pids) for i, pids in neutral.items()
            ],
            "target_answers_or_grades_in_context": False,
        }
        path = OUT / "payloads" / (q.id + ".json")
        if path.exists():
            previous = json.loads(path.read_text())
            if digest(previous) != digest(payload):
                save(
                    OUT / "payload-history" / (q.id + "-" + digest(previous)[:12] + ".json"),
                    previous,
                )
        save(path, payload)
        payloads[q.id] = payload
    return payloads


async def review_sources(only=None):
    payloads = {p.stem: json.loads(p.read_text()) for p in (OUT / "payloads").glob("*.json")}
    payloads = {q: p for q, p in payloads.items() if not only or q in only}
    f = modal.Function.from_name(APP, "review", environment_name="bok")
    sem = asyncio.Semaphore(16)

    async def one(qid, payload):
        key = digest(request_for(payload))
        result_path = OUT / "reviews" / (qid + "-" + key[:16] + ".json")
        handle_path = OUT / "handles" / (qid + "-" + key[:16] + ".json")
        async with sem:
            if result_path.exists():
                result = json.loads(result_path.read_text())
            else:
                if handle_path.exists():
                    handle = modal.FunctionCall.from_id(
                        json.loads(handle_path.read_text())["call_id"]
                    )
                else:
                    handle = await f.spawn.aio(payload)
                    save(handle_path, {"call_id": handle.object_id, "request_key": key})
                result = await handle.get.aio()
                save(result_path, result)
            if "review_error" not in result["review"]:
                validate(payload, result["review"])
            print(
                json.dumps(
                    {
                        "question": qid,
                        "review": result["review"].get("adequate_focal_source"),
                        "error": result["review"].get("review_error"),
                    }
                ),
                flush=True,
            )
            return qid, result

    values = dict(await asyncio.gather(*[one(q, p) for q, p in sorted(payloads.items())]))
    report(values)


def report(values=None):
    # Reconstruct from current exact request identities. An older in-flight batch
    # cannot certify a question whose candidate sources have since changed.
    values = {}
    for p in (OUT / "payloads").glob("*.json"):
        payload = json.loads(p.read_text())
        key = digest(request_for(payload))
        path = OUT / "reviews" / (p.stem + "-" + key[:16] + ".json")
        bound = OUT / "bound-reviews" / path.name
        if bound.exists():
            value = json.loads(bound.read_text())
            validate(payload, value["review"])
            if value["request_key"] != key:
                raise ValueError("Quote-bound review has a different source context")
            values[p.stem] = value
            continue
        if path.exists():
            values[p.stem] = json.loads(path.read_text())
    accepted = {}
    gaps = []
    for qid, result in sorted(values.items()):
        r = result["review"]
        if r.get("adequate_focal_source") and r.get("neutral_passages_do_not_answer_focal_facts"):
            accepted[qid] = result
        else:
            gaps.append(
                {
                    "question": qid,
                    "reason": r.get("review_error") or r.get("needs_additional_source_reason"),
                    "selected": r.get("selected"),
                }
            )
    summary = {
        "reviewed": len(values),
        "adequate": len(accepted),
        "gaps": gaps,
        "frozen_pilot_bundles": 6,
        "expected_questions": 145,
        "pending_reviews": 139 - len(values),
    }
    save(OUT / "source-review-progress.json", summary)
    save(OUT / "accepted-reviews.json", accepted)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["payloads", "review", "status"])
    parser.add_argument("--only", action="append")
    args = parser.parse_args()
    if args.action == "payloads":
        print(json.dumps({"payloads_prepared": len(make_payloads(args.only))}))
    elif args.action == "review":
        asyncio.run(review_sources(args.only))
    else:
        report()


if __name__ == "__main__":
    main()
