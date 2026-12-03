"""Re-extract supplemental legacy HTML using its declared character encoding."""

from __future__ import annotations

import gzip
import json
import re

from agentic_documents.build import extract_html, make_document
from agentic_documents.schemas import digest
from narrative_benchmark_full.source_prepare import OUT, save


def main():
    mapping_path = OUT / "decoding-replacements.json"
    replacements = json.loads(mapping_path.read_text()) if mapping_path.exists() else {}
    for path in sorted((OUT / "fetched").glob("*.json.gz")):
        with gzip.open(path, "rt") as stream:
            record = json.load(stream)
        if record["status"] != "fetched":
            continue
        d = record["document"]
        provenance = d["provenance"]
        if provenance.get("kind") in {
            "visually_transcribed_published_primary_document_excerpt",
            "published_primary_newspaper_article_archival_copy",
        }:
            continue
        if provenance.get("declared_charset_reextraction"):
            continue
        url = provenance.get("requested_url", d["url"])
        raw_path = OUT / "raw" / (digest(url) + ".html.gz")
        if not raw_path.exists() or "pdf" in provenance.get("content_type", ""):
            continue
        with gzip.open(raw_path, "rb") as stream:
            raw = stream.read()
        declarations = re.findall(rb"charset\s*=\s*[\"']?([A-Za-z0-9_-]+)", raw[:8000], re.I)
        if not declarations:
            continue
        charset = declarations[0].decode("ascii").lower()
        encoding = {
            "gb2312": "gb18030",
            "gbk": "gb18030",
            "gb18030": "gb18030",
            "big5": "big5",
            "utf-8": "utf-8",
            "utf8": "utf-8",
        }.get(charset)
        if encoding is None:
            continue
        decoded = raw.decode(encoding, errors="replace")
        title, text, extraction = extract_html(decoded, d["url"])
        if text == d["text"]:
            continue
        repaired = make_document(
            title,
            d["url"],
            text,
            {
                **provenance,
                **extraction,
                "declared_charset_reextraction": charset,
                "decoding_replacement_characters": decoded.count("\ufffd"),
                "invalid_decoded_passages_excluded_from_source_selection": True,
            },
        )
        target = OUT / "fetched" / (digest(url + "#declared-charset-" + charset) + ".json.gz")
        with gzip.open(target, "wt") as stream:
            json.dump(
                {"status": "fetched", "document": repaired.model_dump()}, stream, ensure_ascii=False
            )
        replacements[d["id"]] = repaired.id
    save(mapping_path, replacements)
    path = OUT / "direct-source-bindings.json"
    bindings = json.loads(path.read_text())
    save(
        path,
        {
            q: list(dict.fromkeys(replacements.get(i, i) for i in ids))
            for q, ids in bindings.items()
        },
    )
    print(
        json.dumps(
            {
                "supplemental_decoding_corrections": len(replacements),
                "original_frozen_dataset_edited": False,
            }
        )
    )


if __name__ == "__main__":
    main()
