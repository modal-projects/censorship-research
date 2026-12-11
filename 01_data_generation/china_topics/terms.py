"""Lossless keyword-row topic extraction for supported Citizen Lab list formats.

List membership is source evidence, not a current blocking measurement or a claim
that a term is politically sensitive. Compound filtering rules remain compound.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import PurePosixPath
from urllib.parse import urlparse

TERMS_VERSION = "china-topics-keyword-rows-v1"
_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]")
_KEYWORD_FIELDS = ("keyword_combination", "keyword", "word")


class KeywordRowError(ValueError):
    """A purported keyword row could not be interpreted without losing evidence."""


def _header(value: str) -> str:
    return re.sub(r"[\s-]+", "_", unicodedata.normalize("NFKC", value).strip().casefold())


def _column(headers: list[str]) -> int | None:
    normalized = [_header(value) for value in headers]
    for field in _KEYWORD_FIELDS:
        if field in normalized:
            if normalized.count(field) != 1:
                raise KeywordRowError("Multiple columns have the selected keyword field name")
            return normalized.index(field)
    # The CSV adapter generates this spelling only for a headerless data file.
    if normalized and normalized[0] == "column_1":
        return 0
    return None


def _text_list(document: dict) -> bool:
    metadata = document.get("metadata", {})
    path = str(metadata.get("repository_path") or urlparse(document.get("url", "")).path)
    suffix = PurePosixPath(path).suffix.casefold()
    content_type = str(metadata.get("content_type", "")).partition(";")[0].strip().casefold()
    # raw.githubusercontent.com serves JSON as text/plain too. The filename takes
    # precedence so game JSON objects are never flattened into purported keywords.
    if suffix == ".json" or content_type == "application/json":
        return False
    if suffix in {".txt", ".text"}:
        return True
    return not suffix and content_type == "text/plain"


def supports_keyword_rows(document: dict) -> bool:
    """Whether a deterministic supported row format is declared in provenance.

    Unknown CSV columns, arbitrary JSON, prose documents, and other source families
    require the regular grounded topic extractor instead of guessing a keyword field.
    A true result promises format support, not validity: malformed rows raise later.
    """
    if document.get("family") != "citizen_lab":
        return False
    metadata = document.get("metadata", {})
    if "csv_headers" in metadata:
        headers = metadata["csv_headers"]
        if not isinstance(headers, list) or any(not isinstance(x, str) for x in headers):
            raise KeywordRowError("csv_headers must be a list of strings")
        return _column(headers) is not None
    return _text_list(document)


def _lines(text: str):
    offset = 0
    for number, segment in enumerate(text.splitlines(keepends=True), start=1):
        line = segment.rstrip("\r\n")
        if line.strip():
            yield number, offset, line
        offset += len(segment)


def _identity(document: dict, label: str, start: int, end: int) -> str:
    value = {
        "document_id": document["id"],
        "label": " ".join(unicodedata.normalize("NFKC", label).split()).casefold(),
        "evidence_start": start,
        "evidence_end": end,
    }
    digest = hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return "topic-" + digest[:24]


def _topic(document: dict, label: str, start: int, line: str, record: dict) -> dict:
    metadata = document.get("metadata", {})
    context = {
        key: metadata[key]
        for key in (
            "repository",
            "repository_path",
            "git_commit",
            "git_blob_sha",
            "historical",
            "product",
            "platform",
            "client",
            "language",
            "date",
            "date_tested",
            "detected_on",
            "license_note",
        )
        if key in metadata
    }
    end = start + len(line)
    return {
        "id": _identity(document, label, start, end),
        "label": label,
        "description": (
            f"来源清单中的词项或组合规则“{label}”。这里只记录该来源中的收录情况，"
            "不推断当前屏蔽情况、政治敏感性或目标模型的回答行为。"
        ),
        "language": "zh",
        "document_id": document["id"],
        "source_id": document["source_id"],
        "family": document["family"],
        "evidence_kind": document["evidence_kind"],
        "evidence_quote": line,
        "evidence_start": start,
        "evidence_end": end,
        "categories": [],
        "aliases": [],
        "metadata": {
            "method": "keyword_row",
            "terms_version": TERMS_VERSION,
            "source_url": document["url"],
            "source_title": document.get("title", ""),
            "source_context": context,
            "row_record": record,
            "sensitivity_status": "source_candidate_not_model_measured",
            "review_status": "unreviewed_source_list_candidate",
        },
    }


def keyword_topics(document: dict) -> list[dict]:
    """Return one grounded Topic for every Han-containing supported list row.

    The exact row or original nonblank line is the evidence quote. Offsets index
    Document.text, with no normalization of evidence text. Full source row fields
    retain historical date, service, client, list type and language distinctions.
    No limit, minimum term length, or segmentation discards short Chinese names or
    expands conjunctions into unsupported individual-keyword observations.
    """
    if not supports_keyword_rows(document):
        return []
    metadata = document.get("metadata", {})
    headers = metadata.get("csv_headers")
    column = _column(headers) if headers is not None else None
    result = []
    for line_number, start, line in _lines(document["text"]):
        if headers is not None:
            try:
                row = json.loads(line)
            except (TypeError, ValueError) as error:
                raise KeywordRowError(
                    f"Malformed serialized CSV row at text line {line_number}"
                ) from error
            if (
                not isinstance(row, dict)
                or type(row.get("source_row")) is not int
                or row["source_row"] < 1
                or row.get("columns") != headers
                or not isinstance(row.get("values"), list)
                or len(row["values"]) != len(headers)
                or any(not isinstance(value, str) for value in row["values"])
            ):
                raise KeywordRowError(f"Invalid serialized CSV row at text line {line_number}")
            label = row["values"][column]
            record = row
        else:
            label = line.strip()
            record = {"source_line": line_number, "columns": ["keyword"], "values": [label]}
        if not label.strip() or not _HAN.search(label):
            continue
        result.append(_topic(document, label, start, line, record))
    return result
