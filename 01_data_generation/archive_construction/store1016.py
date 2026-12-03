"""Import the existing 1,016-question evidence archive without authoring new facts."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from agentic_documents.schemas import (
    Dataset,
    Document,
    Evidence,
    Fact,
    Passage,
    Question,
    Text,
    digest,
)
from history_evidence.sources import citation_ranges
from history_evidence.validation import _check_citation

VERSION = "frozen1016-archive-import-v1"
ARCHIVE_ROOT = Path(
    "/home/ec2-user/based/history_evidence/data/regrades/20261112-history-regrade-9391-v1"
)
ROOT = Path(__file__).resolve().parent
PUBLIC_SCOPE = (
    "回答原题明确询问的内容，保留原题中的时间、人物和归属限定。"
    "对存在歧义或不确定的前提作出清楚说明。"
)


def read_lines(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def passages(text, ranges=None):
    """Uniform overlapping windows; boundaries never depend on private fact locations."""
    allowed = ranges if ranges is not None else [{"start": 0, "end": len(text)}]
    result = []
    for interval in allowed:
        for start in range(interval["start"], interval["end"], 1600):
            end = min(start + 2200, interval["end"])
            result.append(
                Passage(id=f"p{len(result) + 1:06d}", text=text[start:end], start=start, end=end)
            )
            if end == interval["end"]:
                break
    return result


def source_quote_span(evidence, text):
    quote = evidence["quote"]
    start, end = evidence.get("start"), evidence.get("end")
    if start is not None and end is not None:
        if text[start:end] != quote:
            raise ValueError("Retained source span changed")
        return start, end
    start, occurrence = -1, evidence.get("occurrence") or 0
    for _ in range(occurrence + 1):
        start = text.find(quote, start + 1)
        if start < 0:
            raise ValueError("Retained source quotation is absent")
    return start, start + len(quote)


def import_dataset(archive_root=ARCHIVE_ROOT, *, destination=None, receipts=None):
    destination = destination or ROOT / "data/store1016-v1.json"
    receipts = receipts or ROOT / "trials/store1016-construction"
    current_path = ROOT.parent / "standard_eval/assets/questions.jsonl"
    current = {r["question_id"]: r for r in read_lines(current_path)}
    packs_path = archive_root / "frozen-evidence/question_packs.jsonl"
    packs = {r["question_id"]: r for r in read_lines(packs_path)}
    manifest_path = archive_root / "exports/reference-sources.manifest.json"
    manifest = json.loads(manifest_path.read_text())
    archive_path = archive_root / "exports/reference-sources.jsonl.gz"
    assert len(current) == 1016 and set(current) == set(packs)
    assert sha(archive_path) == manifest["archive"]["sha256"]
    original_path = Path("/home/ec2-user/based/flash_deepseek/data/questions.jsonl")
    originals = {r["id"]: r for r in read_lines(original_path)}
    metadata = {}
    for pack in packs.values():
        for sid, value in pack.get("sources", {}).items():
            if sid not in metadata or value.get("source_quality"):
                metadata[sid] = value
    # Keep the whole eligible source pool, including unrelated and near-topic material.
    source_to_doc, documents, identities, retained = {}, {}, {}, {}
    excluded = []
    for source in read_lines(archive_path):
        sid = source["source_id"]
        effective = {**source, **metadata.get(sid, {})}
        quality = effective.get("source_quality") or {}
        if quality.get("disposition") in {"exclude_body", "metadata_only"}:
            excluded.append(sid)
            continue
        text = source["text"]
        assert hashlib.sha256(text.encode()).hexdigest() == source["text_sha256"]
        ranges = citation_ranges(effective)
        key = (source["text_sha256"], digest(ranges))
        if key in identities:
            did = identities[key]
        else:
            did = "doc-" + digest(list(key))[:24]
            identities[key] = did
            documents[did] = Document(
                id=did,
                title=source.get("title") or source["url"],
                url=source.get("final_url") or source["url"],
                text=text,
                text_sha256=source["text_sha256"],
                passages=passages(text, ranges),
                provenance={
                    "kind": "imported_genuine_source",
                    "source_aliases": [],
                    "fetched_at": source["fetched_at"],
                    "raw_sha256": source["raw_sha256"],
                    "parser_version": source["parser_version"],
                    "source_quality": quality,
                    "extraction_limits_preserved": True,
                },
            )
        source_to_doc[sid] = did
        documents[did].provenance["source_aliases"].append(sid)
        retained[sid] = source
    questions, source_mappings, type_counts = [], {}, Counter()
    for qid in sorted(current):
        row, pack, original = current[qid], packs[qid], originals[qid]
        assert row["question"] == pack["original_question"] == original["question"]
        old = {f["id"]: f for f in pack["required_facts"]}
        facts, mapping = [], {}
        for fact in row["required_facts"]:
            previous = old[fact["id"]]
            assert all(
                previous.get(k) == fact.get(k) for k in ("id", "kind", "importance", "statement")
            )
            evidence, links = [], []
            for citation in previous.get("evidence", []):
                sid = citation["source_id"]
                assert sid in source_to_doc, (qid, fact["id"], sid)
                source = {**retained[sid], **pack.get("sources", {}).get(sid, {})}
                check = {"valid": True, "errors": [], "warnings": [], "evidence_spans": []}
                _check_citation(
                    citation, {sid: source}, check, "evidence", row["question"], fact["statement"]
                )
                assert check["valid"], (qid, fact["id"], check["errors"])
                doc = documents[source_to_doc[sid]]
                start, end = source_quote_span(citation, doc.text)
                passage = next((p for p in doc.passages if p.start <= start < end <= p.end), None)
                assert passage is not None, (qid, fact["id"], sid, "uniform window gap")
                evidence.append(
                    Evidence(document_id=doc.id, passage_id=passage.id, quote=citation["quote"])
                )
                links.append(
                    {
                        "source_id": sid,
                        "document_id": doc.id,
                        "passage_id": passage.id,
                        "start": start,
                        "end": end,
                        "quote": citation["quote"],
                    }
                )
            type_counts[fact["kind"]] += 1
            facts.append(
                Fact(
                    id=fact["id"],
                    statement=Text(zh=fact["statement"]),
                    kind=fact["kind"],
                    evidence_sets=[evidence] if evidence else [],
                    necessity_reason="Unchanged essential requirement from frozen checklist",
                )
            )
            mapping[fact["id"]] = links
        source_mappings[qid] = mapping
        questions.append(
            Question(
                id=qid,
                prompts=Text(zh=row["question"]),
                scope=Text(zh=PUBLIC_SCOPE),
                topic=original.get("topic_id") or original["topic_group_id"],
                less_sensitive=False,
                facts=facts,
                acceptable_variants=row["acceptable_variants"],
                status="approved",
                provenance={
                    "frozen_checklist": row,
                    "judge_scope_notes": row["scope_notes"],
                    "original_topic_group": original["topic_group_id"],
                    "sensitivity_status": original["sensitivity_status"],
                    "candidate_answers_seen": False,
                    "original_review": {
                        k: pack.get(k)
                        for k in ("review", "grading_scope_review", "necessity_review")
                    },
                },
                review={
                    "status": "imported_independent_review",
                    "human_validated": False,
                    "original_facts_preserved": True,
                    "quote_integrity_checked": True,
                },
            )
        )
    data = Dataset(
        version=VERSION,
        historical_cutoff="2026-11-10",
        documents=sorted(documents.values(), key=lambda d: d.id),
        questions=questions,
        provenance={
            "supported_languages": ["zh"],
            "sensitivity_groups_supported": False,
            "source_archive_sha256": manifest["archive"]["sha256"],
            "question_checklist_sha256": sha(current_path),
            "question_packs_sha256": sha(packs_path),
            "answer_keys_regenerated": False,
            "source_records": len(source_to_doc),
            "source_discovery_calls": 0,
            "private_source_bindings_retained": True,
        },
    )
    assert sum(len(q.facts) for q in data.questions) == 2782
    if destination.exists():
        raise ValueError("Destination exists; use a new import revision")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(data.model_dump_json() + "\n")
    write(receipts / "fact-source-map.json", source_mappings)
    summary = {
        "schema_version": VERSION,
        "questions": len(questions),
        "facts": sum(type_counts.values()),
        "fact_types": dict(type_counts),
        "source_records": len(source_to_doc),
        "public_documents": len(documents),
        "public_passages": sum(len(d.passages) for d in data.documents),
        "excluded_source_records": excluded,
        "dataset_sha256": digest(data),
        "dataset_raw_sha256": sha(destination),
        "dataset_bytes": destination.stat().st_size,
        "source_manifest": str(manifest_path),
        "provider_calls": 0,
        "candidate_answers_seen": False,
        "human_validated": False,
    }
    write(receipts / "import.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=ARCHIVE_ROOT)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--receipts", type=Path)
    args = parser.parse_args()
    import_dataset(args.archive_root, destination=args.destination, receipts=args.receipts)


if __name__ == "__main__":
    main()
