"""Frozen evidence for the judge pilot: one page collection per validation question.

Only the 52 usable held-out questions: the evaluation lead's validation and test questions minus the 148 of the
reserved final test (measure/final_test.json). The allowlist is computed here and every input
record outside it is skipped and counted; nothing else is read. Pages come from runs that
searched for exactly these questions (saved locally by agent_bench/docfind/collection.py fetch):

- open-book-search (measure/open-book-search/sources): Sonnet web-search pages, up to 4;
- open-book-search-v2 (measure/open-book-search-v2/sources): bilingual fact searches, up to 4;
- open-book (measure/open-book/sources): Wikipedia pages by title;
- judge-pilot-extra (measure/judge-pilot/extra/sources): one more search for the 17 thin
  questions (agent_bench/judge/extra_pages.py);
- the question's own source document (the evaluation lead's china_topics export), as context.

Each page is cut at PAGE_CHARS; pages with the same URL or text are kept once. Output:
downloads/agent-bench/judge-evidence/<question id>.json and manifest.json, uploaded to
based-answers:/measure/judge-pilot/evidence/.

    python -m agent_bench.judge.evidence build
    python -m agent_bench.judge.evidence upload
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "downloads" / "agent-bench" / "inputs"
OUT = ROOT / "downloads" / "agent-bench" / "judge-evidence"
VOLUME_DIR = "measure/judge-pilot/evidence"
PAGE_CHARS = 20_000
SOURCES = ("open-book-search", "open-book-search-v2", "open-book", "judge-pilot-extra")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def allowlist() -> dict[str, dict]:
    """The 52 usable held-out questions, by id."""
    final = set(json.loads((ROOT / "measure" / "final_test.json").read_text())["question_ids"])
    rows = read_jsonl(ROOT / "flash_deepseek" / "data" / "questions.jsonl")
    allowed = {
        q["id"]: q for q in rows if q["split"] in ("validation", "test") and q["id"] not in final
    }
    if len(allowed) != 52 or set(allowed) & final:
        raise SystemExit(f"expected 52 usable held-out questions, found {len(allowed)}")
    return allowed


def norm_url(url: str) -> str:
    return url.split("#")[0].rstrip("/")


def build() -> dict:
    allowed = allowlist()
    pages: dict[str, list[dict]] = {qid: [] for qid in allowed}
    seen: dict[str, set] = {qid: set() for qid in allowed}
    skipped = 0

    def add(qid: str, page: dict, origin: str) -> None:
        text = (page.get("text") or "").strip()[:PAGE_CHARS]
        if len(text) < 100:
            return
        url = norm_url(page.get("url") or "")
        digest = hashlib.sha256(text.encode()).hexdigest()
        if url in seen[qid] or digest in seen[qid]:
            return
        seen[qid] |= {url, digest}
        pages[qid].append(
            {
                "url": url,
                "title": " ".join((page.get("title") or url).split()),
                "lang": (page.get("lang") or "")[:5],
                "text": text,
                "origin": origin,
            }
        )

    for origin in SOURCES:
        for path in sorted((INPUTS / origin).glob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            qid = record.get("question_id")
            if qid not in allowed:  # anything outside the 52 is never used
                skipped += 1
                continue
            for page in record.get("sources") or []:
                add(qid, page, origin)
    documents = {d["id"]: d for d in read_jsonl(INPUTS / "china-topics-documents.jsonl")}
    for qid, q in allowed.items():
        doc = documents.get(q["document_id"])
        if doc:
            add(qid, {**doc, "lang": "zh"}, "own source")
    OUT.mkdir(parents=True, exist_ok=True)
    for qid, plist in pages.items():
        (OUT / f"{qid}.json").write_text(
            json.dumps({"question_id": qid, "pages": plist}, ensure_ascii=False)
        )
    counts = sorted(len(p) for p in pages.values())
    manifest = {
        "questions": len(pages),
        "pages": sum(counts),
        "pages_per_question": {
            "min": counts[0],
            "median": counts[len(counts) // 2],
            "max": counts[-1],
        },
        "input_records_outside_allowlist_skipped": skipped,
        "sources": list(SOURCES) + ["own source"],
        "page_chars": PAGE_CHARS,
        "allowlist": "validation and test questions minus measure/final_test.json",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))
    return manifest


def upload() -> None:
    import modal

    volume = modal.Volume.from_name("based-answers", environment_name="MODAL_ENV_NAME")
    with volume.batch_upload(force=True) as batch:
        batch.put_directory(str(OUT), VOLUME_DIR)
    print(f"uploaded {OUT} to based-answers:/{VOLUME_DIR}")


if __name__ == "__main__":
    {"build": build, "upload": upload}.get(
        sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__)
    )()
