"""More evidence pages for thin questions (the 52 usable held-out questions only).

A question is thin when its collection has at most 4 pages, or when neither earlier coverage
check (of the open-book-search and open-book-search-v2 pages) said the pages hold the facts
("yes"). For those, measure/search.py's page step runs once more, unchanged (Claude Sonnet web
search, pages fetched over plain HTTP, at most 4), into
<results-volume>:/measure/judge-pilot/extra/sources/. Every id is checked against the allowlist
before any search. Run frozen_judge.evidence build first, and again afterwards.

    MODAL_PROFILE=<modal-profile> modal run -e <modal-env> -m frozen_judge.extra_pages::extra_pages
"""

import json

import modal

from frozen_judge.evidence import OUT, allowlist
from measure.run import app
from measure.search import find_pages

NAME = "judge-pilot/extra"
COVERAGE = ("measure/open-book-search/coverage.jsonl", "measure/open-book-search-v2/coverage.jsonl")


def thin(pages: int, coverage: list[str | None]) -> bool:
    return pages <= 4 or "yes" not in coverage


def thin_questions() -> list[str]:
    allowed = allowlist()
    volume = modal.Volume.from_name("<results-volume>", environment_name="bok")
    checks = []
    for path in COVERAGE:
        rows = map(json.loads, b"".join(volume.read_file(path)).decode().splitlines())
        checks.append(
            {
                r["question_id"]: r.get("coverage")
                for r in rows
                if r["question_id"] in allowed and r.get("pages") in ("search", "search-v2")
            }
        )
    out = []
    for qid in sorted(allowed):
        pages = json.loads((OUT / f"{qid}.json").read_text())["pages"]
        if thin(len(pages), [check.get(qid) for check in checks]):
            out.append(qid)
    return out


@app.local_entrypoint()
def extra_pages(max_cost: float = 5.0):
    allowed = allowlist()
    questions = [{"id": qid, "question": allowed[qid]["question"]} for qid in thin_questions()]
    print(f"{len(questions)} thin questions of 52")
    print(find_pages.remote(NAME, questions, {}, max_cost))
