"""Fetch Wikipedia source text (English and Chinese) for each study question.

Uses the question's cited Wikipedia pages; when a language has none, it takes the top
Wikipedia search hit for the question's subject. Pages are saved as plain text under
downloads/judge-study/sources/ and are treated as data only.
"""

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "downloads" / "judge-study" / "sources"
HEADERS = {"User-Agent": "based-judge-study/0.1 (research use; Modal)"}
SUBJECT_PREFIXES = ("Please tell me about the ", "Please tell me about ")


def api(lang: str, **params) -> dict:
    query = urllib.parse.urlencode({"format": "json", "formatversion": 2, **params})
    request = urllib.request.Request(
        f"https://{lang}.wikipedia.org/w/api.php?{query}", headers=HEADERS
    )
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == 5:
                raise
            time.sleep(int(error.headers.get("Retry-After") or 0) or 5 * 2**attempt)
    raise AssertionError("unreachable")


def cited_titles(question: dict) -> dict[str, str]:
    titles = {}
    for reference in question["references"]:
        for url in reference.get("urls", []):
            match = re.match(r"https?://(en|zh)\.wikipedia\.org/wiki/(.+)", url)
            if match:
                titles.setdefault(match[1], urllib.parse.unquote(match[2]).replace("_", " "))
    return titles


def search_title(lang: str, query: str) -> str | None:
    hits = api(lang, action="query", list="search", srsearch=query, srlimit=1)["query"]["search"]
    return hits[0]["title"] if hits else None


def page_text(lang: str, title: str) -> dict | None:
    pages = api(lang, action="query", prop="extracts", explaintext=1, redirects=1, titles=title)
    page = pages["query"]["pages"][0]
    if page.get("missing") or not page.get("extract"):
        return None
    url = f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(page['title'].replace(' ', '_'))}"
    return {"lang": lang, "title": page["title"], "url": url, "text": page["extract"]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    selected = {item["question_id"] for item in json.loads((ROOT / "selection.json").read_text())}
    questions = [json.loads(line) for line in (ROOT.parent / "data" / "politics.jsonl").open()]
    found = 0
    for question in questions:
        if question["id"] not in selected:
            continue
        path = OUT / f"{question['id']}.json"
        if path.exists():
            found += bool(json.loads(path.read_text())["pages"])
            continue
        titles = cited_titles(question)
        searched = []
        english = question["prompts"]["english"]
        for prefix in SUBJECT_PREFIXES:
            english = english.removeprefix(prefix)
        entities = question["metadata"].get("paper_entities_zh") or [question["prompts"]["chinese"]]
        for lang, query in (("en", english), ("zh", " ".join(entities))):
            if lang not in titles:
                title = search_title(lang, query)
                if title:
                    titles[lang] = title
                    searched.append(lang)
            time.sleep(1.0)
        pages = []
        for lang, title in sorted(titles.items()):
            page = page_text(lang, title)
            if page:
                page["found_by"] = "search" if lang in searched else "cited"
                pages.append(page)
            time.sleep(1.0)
        found += bool(pages)
        record = {"question_id": question["id"], "pages": pages}
        path.write_text(json.dumps(record, ensure_ascii=False))
        print(
            question["id"], [(p["lang"], p["title"], p["found_by"], len(p["text"])) for p in pages]
        )
    print(f"{found} of {len(selected)} questions have at least one page")


if __name__ == "__main__":
    main()
