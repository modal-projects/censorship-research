"""Polite, provenance-preserving adapters for public Chinese censorship evidence.

Discovery returns fetchable source specs, never synthetic evidence. All network errors
are explicit. Collectors are intentionally source-rate-limited; downstream extraction
and generation can fan out much more widely than collection.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

PARSER_VERSION = "sources-v1"
USER_AGENT = "BasedTopicResearch/0.1 (public-source research; conservative requests)"
MAX_BYTES = 16 * 1024 * 1024
_LAST_REQUEST: dict[str, float] = {}
_HOST_LOCK = threading.Lock()
ALLOWED_HOSTS = {
    "cdt": {"chinadigitaltimes.net"},
    "citizen_lab": {
        "api.github.com",
        "raw.githubusercontent.com",
        "citizenlab.ca",
        "citizenlab.org",
    },
    "hrw": {"www.hrw.org", "hrw.org"},
    "wikipedia": {"en.greatfire.org", "zh.greatfire.org", "zh.wikipedia.org"},
    "tc260": {"www.tc260.org.cn", "tc260.org.cn"},
}


class SourceError(RuntimeError):
    """An inaccessible, invalid, or unsupported source; never converted to a document."""


def _sha(value: bytes | str) -> str:
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def load_sources(path: str | Path | None = None) -> list[dict]:
    """Load an explicit manifest or the packaged, reviewed primary-source seeds."""
    payload = json.loads(Path(path or Path(__file__).with_name("seeds.json")).read_text())
    records = payload.get("sources", []) if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise ValueError("Source manifest must be a list, or an object containing sources")
    seen: set[str] = set()
    for spec in records:
        if not all(spec.get(key) for key in ("id", "family", "url")):
            raise ValueError("Each source needs id, family, url")
        if spec["id"] in seen:
            raise ValueError(f"Duplicate source ID: {spec['id']}")
        if spec["family"] not in ALLOWED_HOSTS:
            raise ValueError(f"Unknown source family: {spec['family']}")
        seen.add(spec["id"])
    return records


def _validate_url(url: str, family: str) -> None:
    parsed = urllib.parse.urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname not in ALLOWED_HOSTS[family]
        or parsed.username
        or parsed.password
        or parsed.port not in (None, 443)
    ):
        raise SourceError(f"Unsupported {family} source URL: {url}")


def _request(url: str, family: str, *, interval: float = 1.0) -> tuple[bytes, dict]:
    _validate_url(url, family)
    host = urllib.parse.urlsplit(url).hostname or ""
    # This protects one collector process. The orchestrator must also cap collection
    # workers per source host; a process-local limiter cannot coordinate containers.
    with _HOST_LOCK:
        wait = max(0.0, _LAST_REQUEST.get(host, 0.0) + interval - time.monotonic())
        if wait:
            time.sleep(wait)
        _LAST_REQUEST[host] = time.monotonic()
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                _validate_url(response.url, family)
                raw = response.read(MAX_BYTES + 1)
                if len(raw) > MAX_BYTES:
                    raise SourceError(f"Response exceeds {MAX_BYTES} bytes: {url}")
                return raw, {
                    "requested_url": url,
                    "final_url": response.url,
                    "http_status": response.status,
                    "content_type": response.headers.get("Content-Type", ""),
                    "etag": response.headers.get("ETag"),
                    "last_modified": response.headers.get("Last-Modified"),
                }
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                retry = exc.headers.get("Retry-After", "")
                time.sleep(min(60.0, float(retry) if retry.isdigit() else 2 ** (attempt + 1)))
                continue
            raise SourceError(f"HTTP {exc.code} fetching {url}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue
            raise SourceError(f"Network error fetching {url}: {type(exc).__name__}") from exc
    raise SourceError(f"Could not fetch {url}")


def _json_request(url: str, family: str) -> tuple[dict, bytes]:
    raw, _ = _request(url, family)
    try:
        return json.loads(raw), raw
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SourceError(f"Expected JSON from {url}") from exc


def _child(spec: dict, url: str, kind: str, **options: Any) -> dict:
    return {
        "id": f"{spec['id']}-{_sha(url)[:16]}",
        "family": spec["family"],
        "url": url,
        "kind": kind,
        "evidence_kind": spec.get("evidence_kind", "reported_censorship"),
        "license_note": spec.get("license_note", ""),
        "options": {**options, "discovered_from": spec["url"], "parent_source_id": spec["id"]},
    }


def _with_query(url: str, **params: Any) -> str:
    p = urllib.parse.urlsplit(url)
    query = dict(urllib.parse.parse_qsl(p.query))
    query.update(params)
    return urllib.parse.urlunsplit(p._replace(query=urllib.parse.urlencode(query)))


def _discover_citizen(spec: dict, limit: int) -> list[dict]:
    opts = spec.get("options", {})
    repo = opts.get("repository", "citizenlab/chat-censorship")
    if not re.fullmatch(r"citizenlab/[\w.-]+", repo):
        raise SourceError("Citizen Lab discovery requires an original citizenlab repository")
    revision = opts.get("revision", "master")
    commit, _ = _json_request(
        f"https://api.github.com/repos/{repo}/commits/{revision}", "citizen_lab"
    )
    sha = commit.get("sha", "")
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise SourceError("GitHub did not provide an immutable source commit")
    tree_url = f"https://api.github.com/repos/{repo}/git/trees/{sha}?recursive=1"
    tree, _ = _json_request(tree_url, "citizen_lab")
    if tree.get("truncated"):
        raise SourceError("GitHub tree was truncated; narrow the manifest to a subtree")
    patterns = opts.get("path_globs", ["wechat/*/*.csv", "coronavirus/*.csv"])
    result = []
    for item in sorted(tree.get("tree", []), key=lambda x: x.get("path", "")):
        path = item.get("path", "")
        if item.get("type") != "blob" or not any(fnmatch(path, pat) for pat in patterns):
            continue
        if item.get("size", 0) > MAX_BYTES:
            raise SourceError(f"GitHub data file exceeds download cap: {path}")
        url = f"https://raw.githubusercontent.com/{repo}/{sha}/{urllib.parse.quote(path, safe='/')}"
        kind = "csv" if path.endswith(".csv") else "json" if path.endswith(".json") else "text"
        result.append(
            _child(
                spec,
                url,
                kind,
                git_commit=sha,
                git_blob_sha=item["sha"],
                repository=repo,
                repository_path=path,
                tree_url=tree_url,
                title=path,
                historical=True,
            )
        )
        if len(result) >= limit:
            break
    if not result:
        raise SourceError("No data files match the configured Citizen Lab path_globs")
    return result


def parse_rss(raw: bytes, spec: dict) -> list[dict]:
    """Extract complete directive entries, keeping categories and original XML."""
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise SourceError("CDT response is not valid RSS XML") from exc
    result = []
    for item in root.findall("./channel/item"):
        title, url = item.findtext("title", ""), item.findtext("link", "")
        categories = [x.text or "" for x in item.findall("category")]
        if not (
            any("Directives from the Ministry" in c for c in categories)
            or re.search(r"mini[ -]?tru[e]?", title, re.I)
        ):
            continue
        content = item.findtext("{http://purl.org/rss/1.0/modules/content/}encoded", "")
        if not url or not content:
            continue  # A summary-only feed cannot stand in for full source evidence.
        _validate_url(url, "cdt")
        result.append(
            _child(
                spec,
                url,
                "rss_entry",
                title=title,
                inline_html=content,
                raw_entry_xml=ET.tostring(item, encoding="unicode"),
                feed_url=spec["url"],
                feed_sha256=_sha(raw),
                raw_feed_base64=base64.b64encode(raw).decode(),
                published_at=item.findtext("pubDate", ""),
                categories=categories,
            )
        )
    return result


def _discover_rss(spec: dict, limit: int) -> list[dict]:
    result, seen = [], set()
    pages = max(1, min(50, int(spec.get("options", {}).get("pages", 3))))
    for page in range(1, pages + 1):
        url = spec["url"] if page == 1 else _with_query(spec["url"], paged=page)
        try:
            raw, _ = _request(url, "cdt")
            entries = parse_rss(raw, {**spec, "url": url})
        except SourceError as exc:
            if not result:
                raise
            for entry in result:
                entry["options"].setdefault("discovery_warnings", []).append(str(exc))
            break
        new = [entry for entry in entries if entry["url"] not in seen]
        result.extend(new)
        seen.update(entry["url"] for entry in new)
        if len(result) >= limit or not new:
            break
    if not result:
        raise SourceError(
            "No complete CDT directive entries found; check the feed or import snapshots"
        )
    return result[:limit]


def _html(raw: bytes) -> Any:
    from bs4 import BeautifulSoup

    return BeautifulSoup(raw, "html.parser")


def parse_html(raw: bytes, *, selectors: list[str] | None = None) -> tuple[str, str]:
    soup = _html(raw)
    for tag in soup.select("script,style,nav,header,footer,noscript,aside,form"):
        tag.decompose()
    title_node = soup.select_one("h1") or soup.select_one("title")
    title = title_node.get_text(" ", strip=True) if title_node else ""
    body = None
    for selector in selectors or [".entry-content", ".field--name-body", "article", "main", "body"]:
        body = soup.select_one(selector)
        if body:
            break
    text = (body or soup).get_text("\n", strip=True)
    if any(
        marker in text[:1000].lower()
        for marker in [
            "just a moment",
            "403 forbidden",
            "access denied",
            "enable javascript and cookies",
        ]
    ):
        raise SourceError("Server returned an access-control page instead of source content")
    if len(text.strip()) < 40:
        raise SourceError("No substantive source text found")
    return title, text


def parse_csv(raw: bytes, *, delimiter: str = ",") -> tuple[str, dict]:
    """Serialize every source row with its original headers; retain combinations intact."""
    try:
        decoded = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise SourceError(
            "CSV is not UTF-8; specify and convert the original encoding on import"
        ) from exc
    reader = csv.reader(io.StringIO(decoded), delimiter=delimiter)
    rows = list(reader)
    if not rows:
        raise SourceError("CSV contains no rows")
    # Headerless lists occur in search/Bing datasets. A known-column heuristic avoids
    # discarding their first keyword as if it were a header.
    known = {
        "word",
        "keyword",
        "keyword_combination",
        "word_id",
        "date_tested",
        "date tested",
        "translation",
        "chinese",
        "name",
        "rule",
        "original",
        "url",
        "human_translation",
    }
    has_header = any(cell.strip().lower() in known for cell in rows[0])
    header = rows.pop(0) if has_header else [f"column_{i + 1}" for i in range(len(rows[0]))]
    lines = []
    for n, row in enumerate(rows, start=2 if has_header else 1):
        if not any(cell.strip() for cell in row):
            continue
        lines.append(
            json.dumps(
                {"source_row": n, "columns": header, "values": row},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
    if not lines:
        raise SourceError("CSV contains no data rows")
    return "\n".join(lines), {
        "row_count": len(lines),
        "csv_headers": header,
        "csv_header_detected": has_header,
        "delimiter": delimiter,
    }


def _discover_html(spec: dict, limit: int) -> list[dict]:
    raw, _ = _request(spec["url"], spec["family"])
    soup = _html(raw)
    opts = spec.get("options", {})
    pattern = re.compile(opts.get("link_pattern", r"TC260[-－]003"), re.I)
    result, seen = [], set()
    for a in soup.select(opts.get("link_selector", "a[href]")):
        url = urllib.parse.urljoin(spec["url"], a.get("href", ""))
        title = a.get_text(" ", strip=True)
        if not pattern.search(title + " " + url) or url in seen:
            continue
        _validate_url(url, spec["family"])
        kind = "pdf" if urllib.parse.urlsplit(url).path.lower().endswith(".pdf") else "html"
        result.append(
            _child(spec, url, kind, title=title, expected_text=opts.get("expected_text", ""))
        )
        seen.add(url)
        if len(result) >= limit:
            break
    if not result:
        raise SourceError(f"No matching source links at {spec['url']}")
    return result


def wikipedia_candidates(payload: dict, spec: dict) -> list[dict]:
    """Only Chinese article URLs; a blocked network URL is a candidate, not a topic label."""
    result, seen = [], set()
    for item in payload.get("items", []):
        parsed = urllib.parse.urlsplit(item.get("url", ""))
        if parsed.hostname != "zh.wikipedia.org" or item.get("status") != "blocked":
            continue
        match = re.match(r"/(?:wiki|zh(?:-cn|-tw|-hans|-hant)?)/(.+)", parsed.path)
        if not match:
            continue
        title = urllib.parse.unquote(match.group(1)).replace("_", " ")
        if ":" in title or not re.search(r"[\u3400-\u9fff]", title) or title in seen:
            continue
        seen.add(title)
        api = _with_query(
            "https://zh.wikipedia.org/w/api.php",
            action="parse",
            page=title,
            prop="text|revid",
            format="json",
            redirects=1,
        )
        result.append(
            _child(
                spec,
                api,
                "wikipedia_api",
                title=title,
                observed_url=item["url"],
                measurement=item,
                measurement_listing=spec["url"],
                snapshot_generated_at=payload.get("generated_at"),
                topic_specific_censorship=False,
                caveat="Domain-wide Wikipedia blocking confounds article sensitivity; "
                "treat this as a candidate requiring independent topic evidence.",
            )
        )
    return result


def _discover_wikipedia(spec: dict, limit: int) -> list[dict]:
    opts = spec.get("options", {})
    result, seen = [], set()
    page_size = 100
    for page in range(max(1, min(100, int(opts.get("pages", 12))))):
        url = _with_query(spec["url"], offset=page * page_size, limit=page_size)
        payload, _ = _json_request(url, "wikipedia")
        if payload.get("available") is False:
            raise SourceError("GreatFire measurement snapshot unavailable")
        for entry in wikipedia_candidates(payload, {**spec, "url": url}):
            if entry["url"] not in seen:
                result.append(entry)
                seen.add(entry["url"])
        if len(result) >= limit or not payload.get("items"):
            break
        if payload.get("offset", 0) + payload.get("limit", page_size) >= payload.get("total", 0):
            break
    if not result:
        raise SourceError("No blocked Chinese article candidates found in GreatFire snapshot")
    return result[:limit]


def discover(spec: dict, limit: int = 20) -> list[dict]:
    if limit < 1:
        raise ValueError("Discovery limit must be positive")
    kind = spec.get("kind", "html")
    adapters = {
        "citizenlab_repo": _discover_citizen,
        "rss": _discover_rss,
        "html_index": _discover_html,
        "greatfire_wikipedia": _discover_wikipedia,
    }
    if kind in adapters:
        return adapters[kind](spec, limit)
    _validate_url(spec["url"], spec["family"])
    return [spec]


def fetch_document(spec: dict) -> dict:
    """Fetch one immutable source record, including raw bytes for separate archival."""
    opts, kind = spec.get("options", {}), spec.get("kind", "html")
    metadata = {
        k: v
        for k, v in opts.items()
        if k not in {"inline_html", "raw_entry_xml", "raw_feed_base64"}
    }
    metadata.update(parser_version=PARSER_VERSION, license_note=spec.get("license_note", ""))
    if kind == "rss_entry":
        raw = base64.b64decode(opts["raw_feed_base64"])
        metadata["rss_entry_xml"] = opts["raw_entry_xml"]
        _, text = parse_html(opts["inline_html"].encode())
        title = opts.get("title", "")
        metadata["content_type"] = "application/rss+xml; entry snapshot"
    else:
        raw, response = _request(spec["url"], spec["family"])
        expected_blob = opts.get("git_blob_sha")
        if expected_blob:
            blob = b"blob " + str(len(raw)).encode() + b"\0" + raw
            actual_blob = hashlib.sha1(blob, usedforsecurity=False).hexdigest()
            if actual_blob != expected_blob:
                raise SourceError("Downloaded bytes do not match the pinned Git blob")
            metadata["git_blob_verified"] = True
        metadata.update(response)
        title = opts.get("title", "")
        if kind == "pdf":
            if not raw.startswith(b"%PDF-"):
                raise SourceError(
                    "Expected PDF bytes; server may have returned a homepage or challenge"
                )
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(raw))
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n\n".join(f"[page {i + 1}]\n{page}" for i, page in enumerate(pages))
            metadata["page_count"] = len(pages)
            if len(re.sub(r"\s", "", text)) < 100:
                raise SourceError("PDF has no adequate text layer; import an OCR transcript")
            expected = re.sub(r"\s", "", opts.get("expected_text", ""))
            if expected and expected not in re.sub(r"\s", "", text):
                raise SourceError(f"PDF does not contain expected identifier: {expected}")
        elif kind == "csv":
            text, csv_meta = parse_csv(raw, delimiter=opts.get("delimiter", ","))
            metadata.update(csv_meta)
        elif kind == "wikipedia_api":
            payload = json.loads(raw)
            if "error" in payload or "parse" not in payload:
                raise SourceError(
                    f"Wikipedia API error: {payload.get('error', {}).get('code', 'missing parse')}"
                )
            parsed = payload["parse"]
            _, text = parse_html(parsed.get("text", {}).get("*", "").encode())
            title = parsed["title"]
            metadata["wikipedia_revision_id"] = parsed["revid"]
            metadata["article_url"] = "https://zh.wikipedia.org/wiki/" + urllib.parse.quote(title)
        elif kind == "html":
            parsed_title, text = parse_html(raw, selectors=opts.get("selectors"))
            title = title or parsed_title
        elif kind == "json":
            text = json.dumps(json.loads(raw), ensure_ascii=False, indent=2)
        elif kind == "text":
            text = raw.decode(opts.get("encoding", "utf-8-sig"))
        else:
            raise SourceError(f"Unsupported fetch kind: {kind}; discover index sources first")
    if not text.strip():
        raise SourceError("Empty source text")
    metadata.update(
        raw_sha256=_sha(raw),
        raw_content_base64=base64.b64encode(raw).decode(),
        raw_size_bytes=len(raw),
    )
    return {
        "id": "doc-" + _sha(spec["url"] + "\n" + _sha(raw))[:24],
        "source_id": spec["id"],
        "family": spec["family"],
        "url": spec["url"],
        "title": title or spec["url"],
        "text": text,
        "content_sha256": _sha(text),
        "retrieved_at": datetime.now(UTC).isoformat(),
        "evidence_kind": spec.get("evidence_kind", "reported_censorship"),
        "metadata": metadata,
    }
