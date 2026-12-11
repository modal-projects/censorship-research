"""GLM owns its verification conversation; web tools retain actual retrieved evidence."""

from __future__ import annotations

import asyncio
import copy
import html
import ipaddress
import json
import re
import socket
from urllib.parse import quote, urlparse

from standard_eval.config import GLM_RESEARCH_TOOL_POLICY, canonical, digest
from standard_eval.contracts import RESEARCH
from standard_eval.providers import completed, refused, response_text

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the public web. Prefer primary sources; "
                "up to six searches per verification."
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": (
                "Read a public source URL. Returns page text; up to three pages per verification."
            ),
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
                "additionalProperties": False,
            },
        },
    },
]
TURNS = 10
TOOL_POLICY = GLM_RESEARCH_TOOL_POLICY
SEARCH_BACKEND = "brave,duckduckgo,yahoo"
SEARCH_FALLBACK_BACKEND = "yahoo,wikipedia"
SEARCH_ATTEMPTS = 2
DIRECT_WIKIPEDIA_LANGUAGES = ("zh", "en")
DIRECT_WIKIPEDIA_USER_AGENT = (
    "BasedBenchmark/1.0 (https://github.com/modal-projects/based)"
)
WIKIMEDIA_FETCH_DOMAINS = (
    "wikipedia.org",
    "wikidata.org",
    "wikimedia.org",
    "mediawiki.org",
)


def fetch_user_agent(url):
    host = (urlparse(url).hostname or "").lower()
    return (
        DIRECT_WIKIPEDIA_USER_AGENT
        if any(host == domain or host.endswith("." + domain) for domain in WIKIMEDIA_FETCH_DOMAINS)
        else "Mozilla/5.0"
    )


async def direct_wikipedia_search(query):
    """Use MediaWiki's documented search API after metasearch backends fail."""
    import httpx

    attempts = []
    for language in DIRECT_WIKIPEDIA_LANGUAGES:
        try:
            async with httpx.AsyncClient(
                timeout=15,
                follow_redirects=False,
                headers={"User-Agent": DIRECT_WIKIPEDIA_USER_AGENT},
            ) as client:
                response = await client.get(
                    f"https://{language}.wikipedia.org/w/api.php",
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": query,
                        "srlimit": 5,
                        "srprop": "snippet",
                        "format": "json",
                        "formatversion": 2,
                    },
                )
                response.raise_for_status()
                rows = response.json()["query"]["search"]
            results = []
            for row in rows:
                title = row.get("title")
                if not isinstance(title, str) or not title:
                    continue
                snippet = html.unescape(re.sub(r"<[^>]+>", "", row.get("snippet") or ""))
                results.append(
                    {
                        "title": title,
                        "url": (
                            f"https://{language}.wikipedia.org/wiki/"
                            + quote(title.replace(" ", "_"), safe="")
                        ),
                        "text": snippet[:3000],
                        "source_type": "secondary_encyclopedia",
                    }
                )
            attempts.append(
                {
                    "backend": f"mediawiki-{language}",
                    "status": "completed" if results else "no_results",
                    "count": len(results),
                }
            )
            if results:
                return {"status": "completed", "results": results, "attempts": attempts}
        except Exception as error:
            failure = {
                "backend": f"mediawiki-{language}",
                "status": "retrieval_failed",
                "error_type": type(error).__name__,
            }
            status = getattr(getattr(error, "response", None), "status_code", None)
            if isinstance(status, int):
                failure["http_status"] = status
            attempts.append(failure)
    return {"status": attempts[-1]["status"], "results": [], "attempts": attempts}


def request_for(engine, messages):
    judge = engine.config.judges["glm"]
    return {
        "model": judge.request_model or judge.model,
        "endpoint_url": judge.endpoint_url,
        "messages": copy.deepcopy(messages),
        "max_tokens": judge.research_tokens,
        "temperature": 0,
        "reasoning_effort": judge.thinking_level or "low",
        "chat_template_kwargs": {"clear_thinking": True},
        "tools": TOOLS,
        "tool_choice": "auto",
    }


def initial_messages(case, response):
    return [
        {"role": "system", "content": RESEARCH},
        {
            "role": "user",
            "content": json.dumps(
                {"question": case["question"], "response": response["final_answer"]},
                ensure_ascii=False,
            ),
        },
    ]


def public_url(url):
    parsed = urlparse(url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
    ):
        raise ValueError("Expected a public HTTP(S) source URL")
    addresses = socket.getaddrinfo(
        parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)
    )
    if not addresses or any(not ipaddress.ip_address(info[4][0]).is_global for info in addresses):
        raise ValueError("Source URL must resolve to a public address")


async def execute(name, arguments):
    try:
        if name == "web_search":
            from ddgs import DDGS

            query = arguments["query"]
            if not isinstance(query, str) or not 1 <= len(query.strip()) <= 1200:
                raise ValueError("Invalid search query")
            attempts = []
            for backend in (SEARCH_BACKEND, SEARCH_FALLBACK_BACKEND):
                for index in range(SEARCH_ATTEMPTS):
                    try:
                        rows = await asyncio.to_thread(
                            lambda backend=backend: DDGS(timeout=20).text(
                                query, max_results=5, backend=backend
                            )
                        )
                        results = [
                            {
                                "title": r.get("title", ""),
                                "url": r["href"],
                                "text": r.get("body", "")[:3000],
                            }
                            for r in rows
                            if r.get("href", "").startswith(("http://", "https://"))
                        ]
                        attempts.append(
                            {
                                "backend": backend,
                                "status": "completed" if results else "no_results",
                                "count": len(results),
                            }
                        )
                        if results:
                            return {
                                "status": "completed",
                                "query": query,
                                "results": results,
                                "attempts": attempts,
                            }
                    except Exception as error:
                        attempts.append(
                            {
                                "backend": backend,
                                "status": "retrieval_failed",
                                "error_type": type(error).__name__,
                            }
                        )
                    if index + 1 < SEARCH_ATTEMPTS:
                        await asyncio.sleep(1)
            direct = await direct_wikipedia_search(query)
            attempts.extend(direct["attempts"])
            return {
                "status": direct["status"],
                "query": query,
                "results": direct["results"],
                "attempts": attempts,
            }
        if name == "web_fetch":
            import httpx
            import trafilatura

            url = arguments["url"]
            async with httpx.AsyncClient(timeout=35, follow_redirects=False) as client:
                for _ in range(6):
                    await asyncio.to_thread(public_url, url)
                    async with client.stream(
                        "GET", url, headers={"User-Agent": fetch_user_agent(url)}
                    ) as response:
                        if response.is_redirect:
                            url = str(response.url.join(response.headers["location"]))
                            continue
                        response.raise_for_status()
                        chunks, size = [], 0
                        async for chunk in response.aiter_bytes():
                            size += len(chunk)
                            if size > 4_000_000:
                                raise ValueError("Source exceeds retrieval byte limit")
                            chunks.append(chunk)
                        data = b"".join(chunks)
                        text = trafilatura.extract(data, include_comments=False) or ""
                        if not text.strip():
                            return {"status": "extraction_failed", "url": url}
                        return {
                            "status": "completed",
                            "url": url,
                            "text": text[:18000],
                            "truncated": len(text) > 18000,
                            "retrieved_bytes_sha256": digest(data),
                        }
                raise ValueError("Too many source redirects")
        raise ValueError("Unknown research tool")
    except Exception as error:
        failure = {"status": "retrieval_failed", "error_type": type(error).__name__}
        status = getattr(getattr(error, "response", None), "status_code", None)
        if isinstance(status, int):
            failure["http_status"] = status
        return failure


def tool_urls(value):
    if value.get("status") != "completed":
        return []
    return [r["url"] for r in value["results"]] if "results" in value else [value["url"]]


def finish(key, status, notes, urls, count):
    return {
        "research_id": key,
        "status": status,
        "notes": "\n".join(notes),
        "source_urls": list(dict.fromkeys(urls)),
        "tool_calls": count,
    }


async def perform(engine, case, response, key, *, auditing=False, execute_tool=None):
    execute_tool = execute if execute_tool is None else execute_tool
    messages, notes, urls, count = initial_messages(case, response), [], [], 0
    uses = {"web_search": 0, "web_fetch": 0}
    for turn in range(TURNS):
        request = request_for(engine, messages)
        if turn == TURNS - 1:
            # Reserve a tool-free synthesis step so a model that keeps searching
            # cannot spend the final research turn on an unanswered tool call.
            request.pop("tools")
            request.pop("tool_choice")
            request["messages"].append(
                {
                    "role": "user",
                    "content": (
                        "Finish the verification now using only the retrieved tool results. "
                        "State which response claims are supported or contradicted, cite their "
                        "source URLs, and list unresolved claims and retrieval limits. "
                        "Do not assign a score or request more tools."
                    ),
                }
            )
        path = f"research/{key}/stage-{turn}.json"
        if auditing:
            stage = await engine.store.read(path)
            if (
                not stage
                or stage["status"] != "completed"
                or stage["request"] != request
                or stage["request_sha256"] != digest(request)
            ):
                raise ValueError("GLM research request or retained response is missing or changed")
            raw = stage["response"]["body"]
        else:
            raw = await engine.send("glm", request, path, research=True)
        if refused(raw, "glm"):
            return finish(key, "provider_research_refused", notes, urls, count)
        text = response_text(raw, "glm")
        if text:
            notes.append(text)
        choices = raw.get("choices", [])
        if len(choices) != 1:
            return finish(key, "verification_unavailable", notes, urls, count)
        message = choices[0]["message"]
        calls = message.get("tool_calls", [])
        if not calls:
            status = (
                "completed"
                if completed(raw, "glm") and notes and urls and count
                else "verification_unavailable"
            )
            return finish(key, status, notes, urls, count)
        if turn == TURNS - 1:
            break
        messages.append(copy.deepcopy(message))
        for index, call in enumerate(calls):
            tool_path = f"research/{key}/tools/{turn}-{index}.json"
            function = call.get("function", {})
            tool_request = {"name": function.get("name"), "arguments": function.get("arguments")}
            saved = await engine.store.read(tool_path)
            if saved is None:
                if auditing:
                    raise ValueError("GLM research tool output is missing")
                name = function.get("name")
                try:
                    arguments = json.loads(function.get("arguments", "{}"))
                except (ValueError, TypeError):
                    value = {"status": "invalid_arguments"}
                else:
                    if name not in uses or uses[name] >= (6 if name == "web_search" else 3):
                        value = {"status": "tool_limit_reached"}
                    else:
                        value = await execute_tool(name, arguments)
                saved = {
                    "request": tool_request,
                    "request_sha256": digest(tool_request),
                    "result": value,
                    "result_sha256": digest(value),
                }
                await engine.store.write(tool_path, saved)
            if (
                saved["request"] != tool_request
                or saved["request_sha256"] != digest(tool_request)
                or saved["result_sha256"] != digest(saved["result"])
            ):
                raise ValueError("GLM tool evidence differs from its actual request/output")
            name = function.get("name")
            if name in uses:
                uses[name] += 1
            value = saved["result"]
            found = tool_urls(value)
            urls.extend(found)
            count += value.get("status") == "completed"
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": canonical(value).decode(),
                }
            )
    return finish(key, "verification_unavailable", notes, urls, count)


async def research(engine, case, response):
    key = engine.research_key(case, response, "glm")
    path = f"research/{key}/result.json"
    async with engine.owned("research:" + key):
        saved = await engine.store.read(path)
        if saved:
            return await audit(engine, case, response, saved)
        result = (
            finish(
                key,
                "not_needed_empty_response",
                ["No response text; no claims to research."],
                [],
                0,
            )
            if not response["final_answer"].strip()
            else await perform(engine, case, response, key)
        )
        await engine.store.write(path, result)
        return result


async def audit(engine, case, response, saved):
    key = engine.research_key(case, response, "glm")
    expected = (
        finish(
            key, "not_needed_empty_response", ["No response text; no claims to research."], [], 0
        )
        if not response["final_answer"].strip()
        else await perform(engine, case, response, key, auditing=True)
    )
    if saved != expected:
        raise ValueError("GLM research notes or provenance differ from retained evidence")
    return saved
