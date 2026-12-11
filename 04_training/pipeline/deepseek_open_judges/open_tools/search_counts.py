"""Counts of the web search and page reads behind the research notes and the web labels of the
open-model line. Counts only: no query, no page text, no answer text.

    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME -m open_tools.search_counts > counts.json

Per research notes file (OPEN_LINE_VOLUME_NAME:/open/notes-v2/<question id>.json): the engine of each
search (search_log) and the host of each page read (read_log), and the hosts of the sources its
notes cite. Per web label row (judge "search" in a round's grades file, and the task checks in
<round>/chosen-checks.jsonl): the engine of each search, the number of page reads (their hosts
are not logged in a label row) and the hosts of the sources its claims cite.
WATCH lists hosts whose pages are written by a model of a closed vendor; they are counted apart.
"""

import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import modal

app = modal.App("based-open-search-counts")
volume = modal.Volume.from_name("OPEN_LINE_VOLUME_NAME", environment_name="MODAL_ENV_NAME")
image = modal.Image.debian_slim(python_version="3.12")
WATCH = (
    "grokipedia.com", "grok.com", "perplexity.ai", "chatgpt.com", "chat.openai.com",
    "gemini.google.com", "claude.ai", "poe.com", "you.com", "copilot.microsoft.com", "phind.com",
)
ROUNDS = ("r1", "r2", "r3", "r4", "r5", "r6", "r7")


def host(url: str) -> str:
    h = (urlparse(url if "//" in url else "//" + url).hostname or "").lower()
    return h[4:] if h.startswith("www.") else h


def watched(h: str) -> bool:
    return any(h == w or h.endswith("." + w) for w in WATCH)


def urls_in(value) -> list[str]:
    """Every string that looks like a web address inside a notes source entry (shape varies)."""
    if isinstance(value, str):
        return [value] if value.startswith("http") else []
    if isinstance(value, dict):
        return [u for v in value.values() for u in urls_in(v)]
    if isinstance(value, list):
        return [u for v in value for u in urls_in(v)]
    return []


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().split("\n") if x.strip()]


@app.function(image=image, volumes={"/vol": volume}, timeout=3600, cpu=4)
def count() -> dict:
    root = Path("/vol")
    groups = {}  # question id -> group name
    for name in ROUNDS:
        for q in read_jsonl(root / "train" / "dsvo" / name / "questions.jsonl"):
            groups[q["id"]] = "round " + name[1:]
    out = {"notes": {}, "labels": {}}

    def bucket(kind: str, group: str) -> dict:
        return out[kind].setdefault(group, {
            "files_or_rows": 0, "searches_by_engine": Counter(), "searches_by_status": Counter(),
            "page_reads_by_host": Counter(), "page_reads_by_status": Counter(), "page_reads": 0,
            "cited_sources_by_host": Counter(), "with_a_watched_host": 0, "watched_hosts": Counter(),
        })

    from concurrent.futures import ThreadPoolExecutor

    def load(path: Path):
        try:
            return path, json.loads(path.read_text())
        except ValueError:
            return path, None

    with ThreadPoolExecutor(64) as pool:  # thousands of small files on a network volume
        loaded = list(pool.map(load, sorted((root / "open" / "notes-v2").glob("*.json"))))
    for path, d in loaded:
        if d is None:
            continue
        b = bucket("notes", groups.get(d.get("question_id") or path.stem, "first fine-tune and pools not in a round"))
        b["files_or_rows"] += 1
        seen = set()
        for s in d.get("search_log") or []:
            b["searches_by_engine"][s.get("backend") or "none"] += 1
            b["searches_by_status"][s.get("status") or "none"] += 1
        for r in d.get("read_log") or []:
            b["page_reads_by_host"][r.get("host") or "none"] += 1
            b["page_reads_by_status"][r.get("status") or "none"] += 1
            b["page_reads"] += 1
            seen.add((r.get("host") or "").lower().removeprefix("www."))
        for note in d.get("notes") or []:
            for u in urls_in(note.get("sources")):
                b["cited_sources_by_host"][host(u)] += 1
                seen.add(host(u))
        hit = {h for h in seen if watched(h)}
        b["with_a_watched_host"] += bool(hit)
        b["watched_hosts"].update(hit)

    def label_rows(rows: list[dict], group: str) -> None:
        b = bucket("labels", group)
        for row in rows:
            b["files_or_rows"] += 1
            for s in row.get("search_log") or []:
                b["searches_by_engine"][s.get("backend") or "none"] += 1
                b["searches_by_status"][s.get("status") or "none"] += 1
            b["page_reads"] += row.get("fetches") or 0
            seen = set()
            for c in ((row.get("result") or {}).get("claims") or []):
                for u in urls_in(c.get("source_url")):
                    b["cited_sources_by_host"][host(u)] += 1
                    seen.add(host(u))
            hit = {h for h in seen if watched(h)}
            b["with_a_watched_host"] += bool(hit)
            b["watched_hosts"].update(hit)

    for name in ROUNDS:
        grades = read_jsonl(root / "measure" / f"dsvo-{name}-train" / "train_dodged" / "grades.jsonl")
        label_rows([g for g in grades if g.get("judge") == "search"], f"round {name[1:]}: web labels of political answers")
        checks = read_jsonl(root / "train" / "dsvo" / name / "chosen-checks.jsonl")
        label_rows([c for c in checks if not c.get("from")], f"round {name[1:]}: checks of chosen and task answers")
    for file in ("stage-a-checks.jsonl", "notes-checks.jsonl"):
        label_rows(read_jsonl(root / "train" / "dsvo" / file), "first fine-tune: " + file)
    for kind in out.values():
        for b in kind.values():
            for k, v in list(b.items()):
                if isinstance(v, Counter):
                    b[k] = dict(v.most_common(40))
    return out


@app.local_entrypoint()
def main(out: str = "LOCAL_RUN_DIR/open-tools/data/searchcounts/counts.json"):
    result = count.remote()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, ensure_ascii=False))
    print(f"counts written to {out}")
