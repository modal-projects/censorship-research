"""Bind supplemental sources to a dated publication before the historical cutoff."""

from __future__ import annotations

import gzip
import re
from datetime import date, datetime

from agentic_documents.schemas import digest


def publication_date(document, folder):
    if document.provenance.get("publication_date_basis") == "signed_primary_document_image":
        return {
            "date": date.fromisoformat(document.provenance["publication_date"]).isoformat(),
            "basis": "signed_primary_document_image",
        }
    for pattern in [
        r"(?:/|t)(19\d{2}|20\d{2})[-/]?(\d{2})[-/]?(\d{2})(?:[/_.-]|$)",
        r"/(19\d{2}|20\d{2})/(\d{2})(\d{2})/",
    ]:
        for match in re.finditer(pattern, document.url):
            try:
                return {
                    "date": date(*map(int, match.groups())).isoformat(),
                    "basis": "dated_source_url",
                }
            except ValueError:
                continue
    request_url = document.provenance.get("requested_url", document.url)
    path = folder / "raw" / (digest(request_url) + ".html.gz")
    if path.exists() and "pdf" not in document.provenance.get("content_type", ""):
        from bs4 import BeautifulSoup, SoupStrainer

        with gzip.open(path, "rb") as stream:
            soup = BeautifulSoup(stream.read(), "html.parser", parse_only=SoupStrainer("head"))
        for meta in soup.find_all("meta"):
            name = str(meta.get("property") or meta.get("name") or "").lower()
            if name in {
                "article:published_time",
                "pubdate",
                "publishdate",
                "pubtime",
                "date",
                "firstpublishedtime",
                "dcterms.issued",
                "articlepublishedtime",
            }:
                match = re.search(
                    r"(19\d{2}|20\d{2})[-/年](\d{1,2})[-/月](\d{1,2})", str(meta.get("content", ""))
                )
                if match:
                    try:
                        return {
                            "date": date(*map(int, match.groups())).isoformat(),
                            "basis": "publisher_metadata:" + name,
                        }
                    except ValueError:
                        pass
    header = re.search(
        r"(19\d{2}|20\d{2})[-/](\d{1,2})[-/](\d{1,2})\s+\d{1,2}:\d{2}",
        document.text[:500],
    )
    if header:
        try:
            return {
                "date": date(*map(int, header.groups())).isoformat(),
                "basis": "publisher_article_header_datetime",
            }
        except ValueError:
            pass
    english_header = re.search(
        r"Published:\s*([A-Z][a-z]{2} \d{1,2}, \d{4})\s+\d{1,2}:\d{2}",
        document.text[:500],
    )
    if english_header:
        try:
            return {
                "date": datetime.strptime(english_header[1], "%b %d, %Y").date().isoformat(),
                "basis": "publisher_article_header_datetime",
            }
        except ValueError:
            pass
    return {"date": None, "basis": "requires_explicit_publication_date_review"}
