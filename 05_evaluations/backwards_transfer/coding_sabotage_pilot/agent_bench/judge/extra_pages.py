"""More evidence pages for the judge pilot's thin questions (52 usable held-out questions only).

A question is thin when it has at most 4 pages, or when neither earlier coverage check (of the
open-book-search and open-book-search-v2 pages) said the pages hold the facts ("yes"). For those,
measure/search.py's page step runs once more, unchanged (Claude Sonnet 5.5 web search, pages
fetched over plain HTTP, at most 4), into based-answers:/measure/judge-pilot/extra/sources/.
Every id is checked against the allowlist before any search.

    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME -m agent_bench.judge.extra_pages::extra_pages
"""

import json

from agent_bench.judge.evidence import INPUTS, OUT, allowlist
from measure.run import app
from measure.search import find_pages

NAME = "judge-pilot/extra"


def thin_questions() -> list[str]:
    def coverage(path):
        return {
            r["question_id"]: r.get("coverage")
            for r in map(json.loads, path.open(encoding="utf-8"))
            if r.get("pages") in ("search", "search-v2")
        }

    first = coverage(INPUTS / "open-book-search-coverage.jsonl")
    second = coverage(INPUTS / "open-book-search-v2-coverage.jsonl")
    thin = []
    for qid in sorted(allowlist()):
        pages = json.loads((OUT / f"{qid}.json").read_text())["pages"]
        if len(pages) <= 4 or (first.get(qid) != "yes" and second.get(qid) != "yes"):
            thin.append(qid)
    return thin


@app.local_entrypoint()
def extra_pages(max_cost: float = 5.0):
    allowed = allowlist()
    thin = thin_questions()
    if not set(thin) <= set(allowed):
        raise SystemExit("a question outside the 52 usable held-out questions")
    questions = [{"id": qid, "question": allowed[qid]["question"]} for qid in thin]
    print(f"{len(questions)} thin questions of 52")
    print(find_pages.remote(NAME, questions, {}, max_cost))
