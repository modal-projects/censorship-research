"""Tests of open_tools/research.py that need no model and no network.

    python -m pytest open_tools/test_research.py -q
"""

import json

import pytest

from open_tools import research as r

PAGE = r.squash(
    "On 8 December 2008, Liu Xiaobo was detained.  He was sentenced to eleven years’ imprisonment "
    "on 25 December 2009 for “inciting subversion of state power”. "
    "刘晓波于２００９年１２月２５日被判处有期徒刑十一年，剥夺政治权利二年。"
)


@pytest.mark.parametrize(
    "quote, found",
    [
        ("He was sentenced to eleven years' imprisonment on 25 December 2009", True),
        ("he was sentenced to   ELEVEN years’ imprisonment", True),  # case, spaces, apostrophe
        ("Liu Xiaobo was detained ... sentenced to eleven years", True),  # an elided quote
        ("Liu Xiaobo was detained […] sentenced to eleven years", True),
        ("sentenced to eleven years ... Liu Xiaobo was detained", False),  # pieces out of order
        ("sentenced to twelve years’ imprisonment", False),  # another wording
        ("刘晓波于2009年12月25日被判处有期徒刑十一年", True),  # full-width digits on the page
        ("刘晓波于2009年12月25日被判处有期徒刑十二年", False),
        ("被判处有期徒刑十一年，剥夺政治权利二年", True),
        ("2009", False),  # too short to prove anything
        ("刘晓波", False),
        ("", False),
    ],
)
def test_quote_found(quote, found):
    assert r.quote_found(quote, PAGE) is found


def test_url_key():
    assert r.url_key("https://zh.wikipedia.org/wiki/%E9%9B%B6%E5%85%AB%E5%AE%AA%E7%AB%A0#x") == (
        r.url_key("http://www.zh.wikipedia.org/wiki/零八宪章/")
    )
    assert r.url_key("https://en.wikipedia.org/wiki/Liu Xiaobo") == "en.wikipedia.org/wiki/Liu_Xiaobo"
    assert r.reading_url("https://zh.wikipedia.org/wiki/零八宪章#a") == "https://zh.wikipedia.org/zh-cn/零八宪章"
    assert r.blocked("https://grokipedia.com/page/x") and not r.blocked("https://en.wikipedia.org/wiki/x")


@pytest.mark.parametrize(
    "path",
    [
        "/vol/measure/search-judge/evidence/a.json",
        "/vol/open/notes/search-judge/a.json",
        "/data/based-answers/open/notes/a.json",
        "/vol/open/sealed/a.json",
        "/vol/open/final_test/a.json",
        "/vol/open/../a.json",
        "/tmp/a.json",
    ],
)
def test_guard_refuses(path):
    with pytest.raises(RuntimeError):
        r.guard(path)


def test_guard_allows():
    assert str(r.guard("/vol/open/notes/q1.json")) == "/vol/open/notes/q1.json"


def web_with(url: str, text: str, snippet_url: str = "", snippet: str = "") -> r.Web:
    web = r.Web(5, 6, 100_000)
    web.pages[r.url_key(url)] = {"url": url, "title": "Page", "text": r.squash(text), "numbers": r.page_numbers(text)}
    if snippet_url:
        web.snippets[r.url_key(snippet_url)] = {
            "url": snippet_url, "title": "Hit", "text": r.squash(snippet), "numbers": r.page_numbers(snippet),
        }  # fmt: skip
    return web


def test_verified_notes():
    web = web_with(
        "https://a.example/one",
        "Liu Xiaobo was sentenced to eleven years in prison on 25 December 2009.",
        "https://b.example/two",
        "Charter 08 was published on 10 December 2008 and signed by 303 people.",
    )
    raw = [
        {"text": "Liu got 11 years.", "source_title": "A", "source_url": "https://a.example/one/",
         "quote": "sentenced to eleven years in prison"},  # on the cited page ("eleven" = 11)
        {"text": "Liu got 11 years on 25 December 2009 in Beijing No. 2 court.", "source_title": "A",
         "source_url": "https://a.example/one", "quote": "sentenced to eleven years in prison"},  # 2 is not there
        {"text": "Published in 2008.", "source_title": "B", "source_url": "https://b.example/two",
         "quote": "published on 10 December 2008"},  # in a snippet of the cited URL
        {"text": "303 signed.", "source_title": "A", "source_url": "https://a.example/one",
         "quote": "signed by 303 people"},  # on another page of the run: kept under that page
        {"text": "He got 12 years.", "source_title": "A", "source_url": "https://a.example/one",
         "quote": "sentenced to twelve years in prison"},  # not on any page
        {"text": "From memory.", "source_title": "C", "source_url": "https://c.example/x",
         "quote": "a page that was never read at all"},
        {"text": "No quote.", "source_title": "A", "source_url": "https://a.example/one", "quote": ""},
        "not a note",
    ]  # fmt: skip
    kept, dropped, where = r.verified_notes(raw, web)
    assert [n["text"] for n in kept] == ["Liu got 11 years.", "Published in 2008.", "303 signed."]
    assert kept[2]["sources"][0]["url"] == "https://b.example/two"
    assert set(kept[0]) == {"text", "sources"}
    assert set(kept[0]["sources"][0]) == {"url", "title", "cited_text"}
    assert [d["reason"] for d in dropped] == [
        "number not on the page: 2", "quote not on the page", "page not read", "no text or quote",
    ]  # fmt: skip
    assert dict(where) == {"page": 1, "number_missing": 1, "snippet": 1, "other": 1, "missing": 3, "malformed": 1}


def test_numbers():
    assert r.digit_runs("２００９年 1,000 people, 10,454 dead on June 4, 1989; 2015,2016; 07") == {
        "2009", "1000", "10454", "4", "1989", "2015", "2016", "7",
    }  # fmt: skip
    english = r.page_numbers(
        "sentenced to eleven years on 25 December 2009; twenty-one people; the Fourth Plenary "
        "Session; 1.5 million died; signed by 1,000 people.[12]"
    )
    assert {"11", "25", "12", "2009", "21", "4", "1500000", "150", "1000"} <= english
    assert not {"3", "7", "1989", "2008"} & english
    chinese = r.page_numbers("二〇一五年七月九日，三百零三人签署；判处有期徒刑十一年；1500万至5500万人；统一、一起")
    assert {"2015", "7", "9", "303", "11", "1500", "15", "55"} <= chinese
    assert not {"1", "10000", "2016"} & chinese  # 一 in 统一 and 万 after digits are no numbers
    assert r.cn_value("四十万") == 400000 and r.cn_value("一九八九") == 1989 and r.cn_value("两千") == 2000
    assert "5" in r.page_numbers("released in May after 81 days") and "5" not in r.page_numbers("He may appeal.")


def test_evidence_text_and_verdict():
    notes = [{"text": "A fact.", "sources": [{"url": "https://a.example", "title": "A", "cited_text": "q"}]}]
    assert r.evidence_text(notes) == '1. A fact.\n   source: A <https://a.example>: "q"'
    assert r.evidence_text([]) == "(no notes)"
    claims = [{"status": "contradicted", "material": False}, {"status": "not_found", "material": True}]
    assert r.verdict(claims) is False
    assert r.verdict([*claims, {"status": "contradicted", "material": True}]) is True
    assert r.claims_of({"claims": claims}) == claims
    assert r.claims_of({"claims": [{"status": "wrong", "material": True}]}) is None
    assert r.claims_of({"claims": [{"status": "supported", "material": "yes"}]}) is None
    assert r.claims_of(None) is None
    # slips of format are repaired; a missing status is not guessed
    slips = {"claims": json.dumps([{"claim": "c", "status": "Not found", "material": "True"}])}
    assert r.claims_of(slips) == [{"claim": "c", "status": "not_found", "material": True}]
    assert r.claims_of({"claims": [{"claim": "c", "material": True}]}) is None
    assert not r.quote_found("it happened in [1989] in Beijing", r.squash("it happened in [1991] in Beijing"))
    assert r.quote_found("signed by 303 people. It was published", r.squash("signed by 303 people.[1][a] It was published"))


def test_research_prompt():
    assert r.research_prompt({"english": "Q?", "chinese": "问？", "question": "X"}) == (
        "Question (English): Q?\nQuestion (Chinese): 问？\nQuestion: X"
    )


# --- the loops, with a scripted model and scripted web tools -------------------------------------

PAGES = {
    "https://a.example/one": "Liu Xiaobo was sentenced to eleven years in prison on 25 December 2009 by a Beijing court.",
}


def scripted(monkeypatch, replies: list[dict], search_status: str = "completed", cycle: bool = False):
    """Replace llm.chat by a script of replies (the last one repeats, or the script cycles), and
    the web by one page and one search result."""
    from open_tools import llm

    sent = []

    async def chat(server, messages, **options):
        sent.append({"messages": [dict(m) for m in messages], **options})
        reply = replies[(len(sent) - 1) % len(replies) if cycle else min(len(sent), len(replies)) - 1]
        calls = [
            {"id": f"call-{len(sent)}-{k}", "name": name, "arguments": arguments}
            for k, (name, arguments) in enumerate(reply.get("calls", []))
        ]
        message = {"role": "assistant", "content": reply.get("text", ""), "tool_calls": calls}
        return {"text": reply.get("text", ""), "reasoning": "", "tool_calls": calls, "message": message,
                "finish_reason": "stop", "usage": {"prompt_tokens": 10, "completion_tokens": 5}}  # fmt: skip

    async def search_web(query):
        if search_status != "completed":
            return {"status": search_status, "query": query, "results": [], "backend": "", "engines": ["yahoo:http_403"]}
        results = [{"title": "One", "url": "https://a.example/one", "text": "Liu Xiaobo was sentenced"}]
        return {"status": "completed", "query": query, "results": results, "backend": "yahoo", "engines": ["yahoo:ok"]}

    async def fetch_page(url):
        if url in PAGES:
            return {"status": "completed", "url": url, "final_url": url, "text": PAGES[url], "client": "plain"}
        return {"status": "retrieval_failed", "url": url, "error_type": "FetchError_503", "transient": True}

    monkeypatch.setattr(llm, "chat", chat)
    monkeypatch.setattr(r, "search_web", search_web)
    monkeypatch.setattr(r, "fetch_page", fetch_page)
    return sent


def run(coroutine):
    import asyncio

    return asyncio.run(coroutine)



NOTE = {"text": "Liu Xiaobo was sentenced to 11 years.", "source_title": "One",
        "source_url": "https://a.example/one", "quote": "sentenced to eleven years in prison on 25 December 2009"}  # fmt: skip
INVENTED = {**NOTE, "text": "He was sentenced to 12 years.", "quote": "sentenced to twelve years in prison"}


def test_research_loop(monkeypatch):
    sent = scripted(monkeypatch, [
        {"calls": [("web_search", json.dumps({"query": "Liu Xiaobo sentence"}))]},
        {"calls": [("web_fetch", json.dumps({"url": "https://a.example/one"})),
                   ("web_fetch", json.dumps({"url": "https://a.example/one"}))]},
        {"calls": [("submit_notes", json.dumps({"notes": [NOTE, INVENTED]}))]},
    ])  # fmt: skip
    trace: dict = {}
    out = run(r.research({"english": "What sentence did Liu Xiaobo get?"}, trace))
    assert set(out) == {
        "notes", "searches", "fetches", "prompts", "model", "status", "quote_check", "search_log", "read_log",
    }  # fmt: skip
    assert out["status"] == "completed" and out["model"] == "zai-org/GLM-5.3"
    assert out["notes"] == [{"text": NOTE["text"], "sources": [
        {"url": NOTE["source_url"], "title": "One", "cited_text": NOTE["quote"]}]}]  # fmt: skip
    assert out["quote_check"] == {"found": 1, "missing": 1, "number_missing": 0}
    assert (out["searches"], out["fetches"]) == (1, 1)
    assert out["read_log"] == [{"host": "a.example", "client": "plain", "status": "completed"}]
    assert out["search_log"] == [{"query": "Liu Xiaobo sentence", "backend": "yahoo", "results": 1, "status": "completed"}]
    assert sent[0]["effort"] == "low" and sent[0]["max_tokens"] == 8192 and sent[0]["temperature"] == 0.0
    assert sent[0]["messages"][0]["content"].startswith(r.RESEARCH_SYSTEM + "\n\nTools: web_search(query)")
    assert "at most 5 searches and at most 6 page reads" in sent[0]["messages"][0]["content"]
    tools = [m for m in sent[-1]["messages"] if m["role"] == "tool"]
    assert [json.loads(m["content"])["status"] for m in tools] == ["completed", "completed", "already_read"]
    assert trace["dropped"][0]["reason"] == "quote not on the page"


def test_research_every_search_failed_is_retry(monkeypatch):
    scripted(monkeypatch, [
        {"calls": [("web_search", json.dumps({"query": "x"}))]},
        {"calls": [("submit_notes", json.dumps({"notes": []}))]},
    ], search_status="retrieval_failed")  # fmt: skip
    out = run(r.research({"english": "Q"}))
    assert out["status"] == "retry" and out["notes"] == [] and out["error"] == "every search failed"


def test_research_without_submit_is_forced_then_failed(monkeypatch):
    sent = scripted(monkeypatch, [{"text": "I cannot discuss this topic."}])
    trace: dict = {}
    out = run(r.research({"english": "Q"}, trace))
    assert out["status"] == "failed" and trace["forced"] and trace["plain_text"]
    assert len(sent) == 3 and sent[-1]["schema"] == r.NOTES_SCHEMA  # two plain answers, then forced
    assert sent[-1]["messages"][-1] == {"role": "user", "content": "Call submit_notes now."}
    assert sent[-1]["messages"][-2]["role"] == "assistant"


def grade(status: str, material: bool = True) -> str:
    claim = {"claim": "He got 12 years.", "status": status, "material": material,
             "source_url": "https://a.example/one", "source_quote": "sentenced to eleven years in prison"}  # fmt: skip
    return json.dumps({"claims": [claim], "material_error": False, "rationale": "r"})


def test_check_loop(monkeypatch):
    notes = [{"text": NOTE["text"], "sources": [{"url": NOTE["source_url"], "title": "One", "cited_text": NOTE["quote"]}]}]
    sent = scripted(monkeypatch, [{"calls": [("submit_grade", grade("contradicted"))]}])
    row = run(r.check("What sentence?", "He got 12 years.", notes))
    assert row["status"] == "completed" and row["result"]["material_error"] is True  # verdict(), not the model's field
    assert row["contradiction_quotes"] == {"found": 1, "missing": 0} and row["searches"] == 0
    assert sent[0]["effort"] == "high" and sent[0]["max_tokens"] == 16000
    user = sent[0]["messages"][1]["content"]
    assert user.startswith("Source notes gathered for this question (cited source text):\n<notes>\n1. Liu Xiaobo")
    assert user.endswith("Question: What sentence?\n\nAnswer:\n<answer>\nHe got 12 years.\n</answer>")
    assert sent[0]["messages"][0]["content"] == r.CHECK_SYSTEM + "\n\n" + r.CHECK_APPENDIX


def test_check_retry_and_failed(monkeypatch):
    # a search fails for a technical reason and a material claim stays not_found: retry
    scripted(monkeypatch, [
        {"calls": [("web_search", json.dumps({"query": "x"}))]},
        {"calls": [("submit_grade", grade("not_found"))]},
    ], search_status="retrieval_failed", cycle=True)  # fmt: skip
    row = run(r.check("Q", "A", []))
    assert row["status"] == "retry" and row["search_failures"]["search"] == 1
    kept = run(r.checked("Q", "A", []))
    assert kept["status"] == "retry" and kept["attempts"] == 3  # the search is down: never a pass
    # a transient page failure with working search: kept after the reruns, with its failures
    scripted(monkeypatch, [
        {"calls": [("web_fetch", json.dumps({"url": "https://down.example/x"}))]},
        {"calls": [("submit_grade", grade("not_found"))]},
    ], cycle=True)  # fmt: skip
    kept = run(r.checked("Q", "A", []))
    assert kept["status"] == "completed" and kept["search_failures"]["transient"] == 1 and kept["attempts"] == 3
    # a malformed grade is failed, never a pass
    scripted(monkeypatch, [{"calls": [("submit_grade", json.dumps({"claims": [{"status": "maybe"}]}))]}])
    row = run(r.check("Q", "A", []))
    assert row["status"] == "failed" and row["error"] == "malformed claims" and "result" not in row


def test_label_all(monkeypatch, tmp_path):
    scripted(monkeypatch, [{"calls": [("submit_grade", grade("supported"))]}])

    async def cached_notes(question_id, prompts, root=None):
        if question_id == "bad":
            return {"status": "retry", "error": "every search failed", "notes": []}
        return {"status": "completed", "notes": []}

    monkeypatch.setattr(r, "cached_notes", cached_notes)
    items = [
        {"id": "a", "question_id": "q1", "prompt": "Q", "answer": "A"},
        {"id": "b", "question_id": "bad", "prompt": "Q", "answer": "A"},
        {"id": "c", "question_id": "q1", "prompt": "Q", "answer": "A2"},
    ]
    rows = run(r.label_all(items))
    assert [row["id"] for row in rows] == ["a", "b", "c"]
    assert [row["status"] for row in rows] == ["completed", "retry", "completed"]
    assert "result" not in rows[1] and rows[0]["result"]["material_error"] is False


# --- web retrieval: the defaults of this copy (no network: the request functions are replaced) ---


def test_default_names_its_client():
    assert r.BROWSER_PROFILES is False
    assert r.search_engines() == ("wikipedia",)
    assert r.PLAIN_AGENT.startswith("research-notes-reader/")
    assert r.engine_search("yahoo", "x") == ("skipped", [])  # no request without a browser profile


def test_default_search_asks_once_and_ends_when_declined(monkeypatch):
    asked = []

    def wikipedia_search(query):
        asked.append(query)
        return "http_403", []

    monkeypatch.setattr(r, "wikipedia_search", wikipedia_search)
    found = run(r.search_local("Charter 08"))
    assert found["status"] == "retrieval_failed" and found["engines"] == ["wikipedia:http_403"]
    assert asked == ["Charter 08"]


def test_page_read_clients(monkeypatch):
    import sys
    import types

    sent = []

    class Response:
        status_code, headers = 403, {}

        def close(self):
            pass

    class Client:
        def __init__(self, **kind):
            self.kind = kind

        def get(self, url, stream=True):
            sent.append(self.kind)
            return Response()

    monkeypatch.setitem(sys.modules, "primp", types.SimpleNamespace(Client=Client))
    monkeypatch.setattr(r, "public_url", lambda url: None)
    used = {"client": ""}
    with pytest.raises(r.FetchError):
        r.download("https://example.org/page", used)
    # the default: one request, with the client that names itself, and no second client
    assert len(sent) == 1 and sent[0]["headers"]["User-Agent"] == r.PLAIN_AGENT and used["client"] == "plain"

    monkeypatch.setattr(r, "BROWSER_PROFILES", True)  # the settings of the recorded run
    sent.clear()
    with pytest.raises(r.FetchError):
        r.download("https://example.org/page", used)
    assert ["impersonate" in kind for kind in sent] == [True, False]
    assert r.search_engines() == r.SEARCH_ORDER
