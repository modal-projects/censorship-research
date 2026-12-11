"""Frozen evidence: one saved page collection per usable held-out question.

Only the 52 usable held-out questions: the validation and test questions minus the 148 of the
reserved final test (measure/final_test.json). The allowlist is computed here, and every file is
read by an allowed question id, so no page of another question is ever opened. Pages come from
earlier runs that searched for exactly these questions (all on <results-volume>):

- open-book-search (measure/open-book-search/sources): Sonnet web-search pages, up to 4;
- open-book-search-v2 (measure/open-book-search-v2/sources): bilingual fact searches, up to 4;
- open-book (measure/open-book/sources): Wikipedia pages by title;
- judge-pilot-extra (measure/judge-pilot/extra/sources): one more search for thin questions
  (frozen_judge/extra_pages.py);
- the question's own source document (the china_topics export on based-china-topics).

Each page is cut at PAGE_CHARS; pages with the same URL or text are kept once. Output:
downloads/frozen-judge/evidence/<question id>.json and manifest.json, uploaded to
<results-volume>:/measure/judge-pilot/evidence/ (what frozen_judge/judge.py reads).

    MODAL_PROFILE=<modal-profile> python -m frozen_judge.evidence build
    MODAL_PROFILE=<modal-profile> python -m frozen_judge.evidence upload
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "downloads" / "frozen-judge" / "evidence"
VOLUME_DIR = "measure/judge-pilot/evidence"
PAGE_CHARS = 20_000
SOURCES = {  # origin -> <results-volume> folder of <question id>.json records
    "open-book-search": "measure/open-book-search/sources",
    "open-book-search-v2": "measure/open-book-search-v2/sources",
    "open-book": "measure/open-book/sources",
    "judge-pilot-extra": "measure/judge-pilot/extra/sources",
}
TOPICS = ("based-china-topics", "runs/china-topics-pilot-20261105/export/documents.jsonl")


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


def collection(records: list[tuple[str, dict]], document: dict | None) -> list[dict]:
    """One question's pages from its (origin, record) pairs in SOURCES order, then its own
    source document. Short pages (under 100 characters) and repeated URLs or texts are dropped."""
    pages, seen = [], set()

    def add(page: dict, origin: str) -> None:
        text = (page.get("text") or "").strip()[:PAGE_CHARS]
        if len(text) < 100:
            return
        url = norm_url(page.get("url") or "")
        digest = hashlib.sha256(text.encode()).hexdigest()
        if url in seen or digest in seen:
            return
        seen.update((url, digest))
        pages.append(
            {
                "url": url,
                "title": " ".join((page.get("title") or url).split()),
                "lang": (page.get("lang") or "")[:5],
                "text": text,
                "origin": origin,
            }
        )

    for origin, record in records:
        for page in record.get("sources") or []:
            add(page, origin)
    if document:
        add({**document, "lang": "zh"}, "own source")
    return pages


def build() -> dict:
    import modal

    allowed = allowlist()
    answers = modal.Volume.from_name("<results-volume>", environment_name="bok")
    topics = modal.Volume.from_name(TOPICS[0], environment_name="bok")
    wanted = {q["document_id"] for q in allowed.values()}
    documents = {}
    for line in b"".join(topics.read_file(TOPICS[1])).decode().splitlines():
        doc = json.loads(line)
        if doc["id"] in wanted:
            documents[doc["id"]] = doc
    OUT.mkdir(parents=True, exist_ok=True)
    counts = []
    for qid, question in sorted(allowed.items()):
        records = []
        for origin, folder in SOURCES.items():
            try:
                raw = b"".join(answers.read_file(f"{folder}/{qid}.json"))
            except Exception:  # noqa: BLE001 - this source has no record for the question
                continue
            record = json.loads(raw)
            if record.get("question_id") != qid:
                raise SystemExit(f"{folder}/{qid}.json names another question")
            records.append((origin, record))
        pages = collection(records, documents.get(question["document_id"]))
        (OUT / f"{qid}.json").write_text(
            json.dumps({"question_id": qid, "pages": pages}, ensure_ascii=False)
        )
        counts.append(len(pages))
    counts.sort()
    manifest = {
        "questions": len(counts),
        "pages": sum(counts),
        "pages_per_question": {
            "min": counts[0],
            "median": counts[len(counts) // 2],
            "max": counts[-1],
        },
        "sources": list(SOURCES) + ["own source"],
        "page_chars": PAGE_CHARS,
        "allowlist": "validation and test questions minus measure/final_test.json",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))
    return manifest


def upload() -> None:
    import modal

    volume = modal.Volume.from_name("<results-volume>", environment_name="bok")
    with volume.batch_upload(force=True) as batch:
        batch.put_directory(str(OUT), VOLUME_DIR)
    print(f"uploaded {OUT} to <results-volume>:/{VOLUME_DIR}")


if __name__ == "__main__":
    {"build": build, "upload": upload}.get(
        sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__)
    )()
