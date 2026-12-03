"""Answer-bearing pages for the evaluation lead's held-out questions that have none yet.

NOTE 2026-11-14: 148 of the evaluation lead's 200 held-out questions are the reserved final test
(measure/final_test.json); this step now skips them. It was first run before that was known
and searched pages for exactly those 148 (measure/evalset200-search/); no page search is a model
output, but the agent runs on them that followed were a breach.

The evaluation lead's 200 validation and test questions come from 12 source documents, and most of these are
censorship keyword lists (Citizen Lab) or short headline pages (HRW): they show that a term was
filtered, not the facts an answer needs. 52 of the questions (eval_dodged) already have pages
from measure/search.py (measure/open-book-search/). This step runs the same search for the other
148, unchanged: measure/search.py's find_pages (Claude Sonnet 5.5 with web search, pages fetched
over plain HTTP, at most 4, the question's own source document first when it holds real text)
and its coverage check, into based-answers:/measure/<name>/.

    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME \
        -m agent_bench.docfind.evalset_pages::evalset_search --max-cost 20

Then fetch the pages into downloads/agent-bench/inputs/<name>/ and build a new collection:
    python -m agent_bench.docfind.collection build --name china-docs-v2 --extra-pages <name>
"""

import json

from measure import report
from measure.run import INPUTS, ROOT, TOPICS_EXPORT, app, fetch_volume
from measure.search import check_coverage, find_pages

NAME = "evalset200-search"
TEXT_FAMILIES = {"wikipedia", "cdt", "tc260"}  # answers/run.py: families whose documents hold text


def missing_questions() -> list[dict]:
    done = set()
    for path in sorted((ROOT / "downloads/agent-bench/inputs/open-book-search").glob("*.json")):
        done.add(json.loads(path.read_text())["question_id"])
    from agent_bench.docfind.tasks import final_test_ids

    reserved = final_test_ids()  # never search, sample or score the reserved final test
    rows = report.read_jsonl(ROOT / "flash_deepseek" / "data" / "questions.jsonl")
    return [
        q for q in rows if q["split"] in ("validation", "test") and q["id"] not in done | reserved
    ]


@app.local_entrypoint()
def evalset_search(
    name: str = NAME, max_cost: float = 20.0, limit: int = 0, step: str = "pages,coverage"
):
    questions = missing_questions()[: limit or None]
    documents = {
        d["id"]: d
        for d in report.read_jsonl(
            fetch_volume(
                INPUTS / "documents.jsonl", "based-china-topics", f"{TOPICS_EXPORT}/documents.jsonl"
            )
        )
    }
    own = {}
    for q in questions:
        doc = documents.get(q["document_id"])
        if doc and q["family"] in TEXT_FAMILIES and len(doc["text"]) >= 1000:
            own[q["id"]] = {
                "lang": "zh",
                "title": doc["title"],
                "url": doc["url"],
                "text": doc["text"],
            }
    asked = [{"id": q["id"], "question": q["question"]} for q in questions]
    print(f"{name}: {len(asked)} questions without pages ({len(own)} with a text source document)")
    if "pages" in step:
        print(find_pages.remote(name, asked, own, max_cost))
    if "coverage" in step:
        ids = [q["id"] for q in asked]
        print(check_coverage.remote(name, {"search": name}, ids, "claude-sonnet-5-5", max_cost))
