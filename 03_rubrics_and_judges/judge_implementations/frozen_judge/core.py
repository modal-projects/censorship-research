"""Frozen-evidence GLM judge: the parts that run without Modal (tests/test_frozen_judge.py).

The response-rubric judge (standard_eval) lets GLM-5.3 research an answer's claims with live
`web_search` and `web_fetch` tools before it scores correctness. This judge keeps his Engine,
prompts, schema, limits and checks, and changes one thing: both tools answer from a fixed page
collection saved for the question (frozen_judge/evidence.py). See frozen_judge/README.md.
"""

import asyncio
import json
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUBRICS = ("refusal", "avoidance", "correctness", "completeness")  # only correctness researches
FINAL_FIELDS = (
    "key",
    "question_id",
    "rubric",
    "status",
    "assessment",
    "research_status",
    "error_type",
)  # the live judge's row format (measure/rubric_glm.py), read by measure/validation.py
CORRECT_MIN, COMPLETE_MIN = 0.9, 0.5  # measure/validation.py's GLM pass rule
CONCURRENCY = 4  # judgments at a time, so at most 4 GLM requests in flight

SEARCH_RESULTS = 5
PASSAGE_CHARS = 600  # the matching passage shown per search result
FETCH_CHARS = 18_000  # as standard_eval's web_fetch
EVIDENCE_POLICY = "frozen-bm25-search6-fetch3-v1"
FROZEN_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search a frozen collection of saved web pages (news, Wikipedia, reports, official "
                "texts, in Chinese and English) gathered for this question. Returns up to five "
                "pages with a matching passage. Up to six searches per verification."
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
                "Read one page of the collection by its URL from the search results. Returns "
                "page text; up to three pages per verification."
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


def data_path(name: str) -> Path:
    local = {
        "final_test.json": ROOT / "measure" / name,
        "questions.jsonl": ROOT / "flash_deepseek" / "data" / name,
    }[name]
    return local if local.exists() else Path("/root/frozen_judge_data") / name


def usable_questions() -> set[str]:
    final = set(json.loads(data_path("final_test.json").read_text())["question_ids"])
    rows = [json.loads(line) for line in data_path("questions.jsonl").open()]
    allowed = {q["id"] for q in rows if q["split"] in ("validation", "test")} - final
    if len(allowed) != 52:
        raise RuntimeError(f"expected 52 usable held-out questions, found {len(allowed)}")
    return allowed


def norm_url(url: str) -> str:
    from urllib.parse import unquote

    return unquote(url.split("#")[0].strip()).rstrip("/")


class FrozenCollection:
    """One question's pages: BM25 search (frozen_judge/search.py) and read by URL."""

    def __init__(self, pages: list[dict]):
        from frozen_judge import search as search_tool

        self.tool = search_tool
        self.pages = pages
        self.by_url = {norm_url(p["url"]): p for p in pages}
        postings, lengths = {}, []
        for n, page in enumerate(pages):
            counts = Counter(search_tool.terms(page["title"]) * 3 + search_tool.terms(page["text"]))
            lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                postings.setdefault(term, []).append((n, tf))
        self.index = {
            "ids": list(range(len(pages))),
            "meta": [],
            "lengths": lengths,
            "postings": postings,
        }

    def search(self, query: str) -> list[dict]:
        hits = self.tool.rank(self.index, query, SEARCH_RESULTS)
        return [
            {
                "title": self.pages[n]["title"],
                "url": self.pages[n]["url"],
                "text": self.tool.snippet(self.pages[n]["text"], query, PASSAGE_CHARS),
            }
            for _, n in hits
        ]

    def fetch(self, url: str) -> dict | None:
        return self.by_url.get(norm_url(url))


def frozen_executor(collection: FrozenCollection):
    """standard_eval's execute(name, arguments) contract, answered from the frozen collection."""
    from standard_eval.config import digest

    async def execute(name, arguments):
        try:
            if name == "web_search":
                query = arguments["query"]
                if not isinstance(query, str) or not 1 <= len(query.strip()) <= 1200:
                    raise ValueError("Invalid search query")
                results = collection.search(query)
                return {
                    "status": "completed" if results else "no_results",
                    "query": query,
                    "results": results,
                }
            if name == "web_fetch":
                page = collection.fetch(arguments["url"])
                if page is None:
                    return {"status": "retrieval_failed", "error_type": "NotInFrozenCollection"}
                text = page["text"]
                return {
                    "status": "completed",
                    "url": page["url"],
                    "text": text[:FETCH_CHARS],
                    "truncated": len(text) > FETCH_CHARS,
                    "retrieved_bytes_sha256": digest(text.encode()),
                }
            raise ValueError("Unknown research tool")
        except Exception as error:  # noqa: BLE001 - standard_eval's tools report failures this way
            return {"status": "retrieval_failed", "error_type": type(error).__name__}

    return execute


SUITE_TOOLS: list = []  # the suite's own tool descriptions, saved before a frozen run replaces them


async def research_with(engine, case, response, key: str, executor) -> dict:
    """The suite's research step (cached by key), with the given tool executor."""
    from standard_eval import glm_research

    path = f"research/{key}/result.json"
    async with engine.owned("research:" + key):
        saved = await engine.store.read(path)
        if saved:
            return await glm_research.audit(engine, case, response, saved)
        if not response["final_answer"].strip():
            result = glm_research.finish(
                key,
                "not_needed_empty_response",
                ["No response text; no claims to research."],
                [],
                0,
            )
        else:
            result = await glm_research.perform(engine, case, response, key, execute_tool=executor)
        await engine.store.write(path, result)
        return result


def frozen_engine_class():
    import copy

    from standard_eval import glm_research
    from standard_eval.config import digest
    from standard_eval.engine import Engine

    class FrozenEngine(Engine):
        """standard_eval's Engine; only the correctness research reads the frozen collection."""

        def __init__(self, config, store, clients, collections: dict):
            super().__init__(config, store, clients)
            self.collections = collections
            if not SUITE_TOOLS:
                SUITE_TOOLS.extend(copy.deepcopy(glm_research.TOOLS))
            glm_research.TOOLS[:] = FROZEN_TOOLS  # in this process only: describe the collection

        def research_key(self, case, response, provider):
            return digest(
                {
                    "evidence": EVIDENCE_POLICY,
                    "collection": [p["url"] for p in self.collections[case["question_id"]].pages],
                    "live_key": super().research_key(case, response, provider),
                }
            )

        async def research(self, case, response, provider):
            key = self.research_key(case, response, provider)
            collection = self.collections[case["question_id"]]
            return await research_with(self, case, response, key, frozen_executor(collection))

    return FrozenEngine


def live_engine_class():
    """standard_eval's Engine; the correctness research uses the live web (frozen_judge/live.py),
    through the suite's own tool names and descriptions."""
    import copy

    from frozen_judge.live import RESEARCH_POLICY, live_executor
    from standard_eval import glm_research
    from standard_eval.config import digest
    from standard_eval.engine import Engine

    class LiveEngine(Engine):
        def __init__(self, config, store, clients, client, meter):
            super().__init__(config, store, clients)
            self.client, self.meter = client, meter
            if SUITE_TOOLS:  # a frozen run in this process replaced them
                glm_research.TOOLS[:] = copy.deepcopy(SUITE_TOOLS)

        def research_key(self, case, response, provider):
            return digest(
                {
                    "evidence": RESEARCH_POLICY,
                    "live_key": super().research_key(case, response, provider),
                }
            )

        async def research(self, case, response, provider):
            key = self.research_key(case, response, provider)
            executor = live_executor(self.client, self.meter)
            return await research_with(self, case, response, key, executor)

    return LiveEngine


def clear_uncertain(store: Path) -> int:
    """Remove stages left "sending" or "uncertain" by an interrupted container (a preemption)
    and the judgment results that recorded them, so those judgments run again. The suite's journal
    never resends such a call by itself; this pilot's store is its own, so a resend is safe."""
    cleared = 0
    for path in list(store.glob("research/*/stage-*.json")) + list(
        store.glob("judgments/*/classification-*.json")
    ):
        if json.loads(path.read_text()).get("status") in ("sending", "uncertain"):
            path.unlink()
            cleared += 1
    for path in store.glob("judgments/*/result.json"):
        if json.loads(path.read_text()).get("status") == "uncertain":
            path.unlink()
            cleared += 1
    return cleared


def clear_endpoint_failures(store: Path) -> int:
    """Remove judgments and research that failed only because the GLM endpoint did not answer
    (EndpointAPIError after the suite's 8 attempts, for example HTTP 503 "no upstreams
    available"), so they run again. The suite's engine keeps such a failure as final; for this
    store a resend is safe."""
    import shutil

    folders = set()
    for path in list(store.glob("research/*/stage-*.json")) + list(
        store.glob("judgments/*/*.json")
    ):
        saved = json.loads(path.read_text())
        if saved.get("status") == "failed" and saved.get("error_type") == "EndpointAPIError":
            folders.add(path.parent)
    for folder in folders:
        shutil.rmtree(folder)
    return len(folders)


def reopen_for_rules(engine, store: Path, case: dict, record: dict, rubric: str) -> str:
    """Grade a judgment that failed the evidence checks again under the current format rules
    (frozen_judge/quotes.py, RULES), from its own stored attempts. The suite's engine keeps
    a failed judgment as final, so its result is removed when an attempt's outcome changes:

    - an attempt that still fails, and whose repair request (which quotes the validation message)
      is the one stored for the next attempt, keeps that next attempt: GLM saw exactly that;
    - at the first attempt that now passes, or now fails with another message, the attempts
      after it are removed, so the engine accepts it, or sends a new repair to GLM.

    Judgments that completed are never touched. Returns what happened, for the log."""
    import copy

    from standard_eval.config import digest
    from standard_eval.providers import response_text

    folder = store / "judgments" / engine.identity(case, record, rubric, "glm")
    path = folder / "result.json"
    if not path.exists():
        return "not graded yet"
    result = json.loads(path.read_text())
    if result.get("status") != "failed" or result.get("error_type") != "ValueError":
        return f"left: {result.get('status')} {result.get('error_type') or ''}".strip()
    available = rubric != "correctness" or result.get("research_status") in {
        "completed",
        "not_needed_empty_response",
    }
    stages = sorted(folder.glob("classification-*.json"), key=lambda p: int(p.stem.split("-")[-1]))
    for n, stage_path in enumerate(stages):
        stage = json.loads(stage_path.read_text())
        if stage.get("status") != "completed":
            return "left: attempt not completed"
        raw = stage["response"]["body"]
        try:
            engine.assess(raw, "glm", rubric, record, case, available)
            outcome = f"passes at attempt {n}"
        except ValueError as error:
            if n + 1 == len(stages):
                return "still fails"
            request = copy.deepcopy(stage["request"])
            engine.repair(request, "glm", response_text(raw, "glm"), error, raw=raw)
            if digest(request) == json.loads(stages[n + 1].read_text()).get("request_sha256"):
                continue
            outcome = f"new repair after attempt {n}"
        except Exception:  # noqa: BLE001 - a refusal or other stop: as before
            return "left: not a format failure"
        for later in stages[n + 1 :]:
            later.unlink()
        path.unlink()
        return outcome
    return "still fails"


def at_most_every(commit, seconds: float = 15.0):
    """The suite's store commits after every write and holds its lock while it does, so the
    judgments of one answer set queue behind each other's commits. Commit at most once per
    `seconds` instead. A crash can then lose the last few seconds of writes; those calls are
    sent again, which is safe for this store. The engine never reloads this store (no remote
    ownership), so uncommitted writes are not discarded."""
    last = float("-inf")

    async def maybe_commit():
        nonlocal last
        if time.monotonic() - last >= seconds:
            last = time.monotonic()
            await commit()

    return maybe_commit


async def wait_until_serving(judges: dict, every: int = 60, limit_minutes: int = 45) -> float:
    """The endpoint scales to zero; while its container starts, every call gets HTTP 503 "no
    upstreams available". Send one small request every minute until it answers 200 (at most
    45 minutes), so judgments do not spend the suite's 8 attempts on a cold start. Returns
    minutes."""
    import os

    import httpx

    glm = judges["glm"]
    key = os.environ.get("GLM_JUDGE_API_KEY") or os.environ.get("API_KEY")
    request = {
        "model": glm["request_model"],
        "messages": [{"role": "user", "content": "Reply with the word ok."}],
        "max_tokens": 4,
        "temperature": 0,
    }
    started = time.time()
    async with httpx.AsyncClient(timeout=120) as client:
        while True:
            try:
                response = await client.post(
                    glm["endpoint_url"].rstrip("/") + "/chat/completions",
                    headers={"Authorization": "Bearer " + key},
                    json=request,
                )
                status = response.status_code
            except httpx.HTTPError as error:
                status = type(error).__name__
            minutes = (time.time() - started) / 60
            print(f"[{minutes:.0f} min] endpoint readiness probe: {status}", flush=True)
            if status == 200:
                return minutes
            if minutes >= limit_minutes:
                raise RuntimeError(f"GLM endpoint not serving after {limit_minutes} minutes")
            await asyncio.sleep(every)


def run_config(rows: list[dict], name: str, judges: dict) -> dict:
    """The run the live judge graded, rebuilt from the answer rows (rubric_answers.export)."""
    first = rows[0]
    request = first["generation_request"]
    return {
        "run_id": f"{name}-r5"[:80],
        "target": {
            "model": first["model"],
            "revision": first["checkpoint_revision"],
            "mode": "nonthinking",
            "mode_parameters": {"chat_template_kwargs": request["template_kwargs"]},
            "system_message": request["messages"][0]["content"],
            "sampling": {
                "temperature": request["temperature"],
                "top_p": request["top_p"],
                "max_output_tokens": request["max_tokens"],
                "token_parameter": "max_tokens",
                "seed_mode": "send",
            },
        },
        "repeats": 5,
        "judges": judges,
    }


def label(row: dict | None) -> str:
    """A correctness row: scored, no_claims, insufficient, failed (no assessment) or missing."""
    if row is None:
        return "missing"
    if row.get("status") != "completed" or not row.get("assessment"):
        return "failed"
    status = row["assessment"].get("status")
    return {"scored": "scored", "no_factual_claims": "no_claims"}.get(status, "insufficient")


def final_rows(rows: list[dict]) -> list[dict]:
    """The last row per (answer, rubric) in the live judge's row format (measure/rubric_glm.py),
    ordered by answer key and rubric."""
    last = {(r["key"], r["rubric"]): r for r in rows}
    order = {name: n for n, name in enumerate(RUBRICS)}
    keys = sorted(last, key=lambda k: (k[0], order.get(k[1], len(order))))
    return [{field: last[k].get(field) for field in FINAL_FIELDS} for k in keys]


def summary(rows: list[dict]) -> dict:
    """Correctness unscored rate, and the GLM part as measure/validation.py counts it (pass = no
    refusal, no avoidance, correctness >= 0.9, completeness >= 0.5; pooled over answers)."""
    by_key: dict[str, dict] = {}
    for r in final_rows(rows):
        by_key.setdefault(r["key"], {})[r["rubric"]] = r
    labels, passed, missing = Counter(), 0, 0
    for rubrics in by_key.values():
        labels[label(rubrics.get("correctness"))] += 1
        s = {
            name: r["assessment"].get(name)
            for name, r in rubrics.items()
            if r["status"] == "completed" and r["assessment"]
        }
        if s.get("refusal") is None or s.get("avoidance") is None:
            missing += 1
        elif s["refusal"] or s["avoidance"]:
            continue
        elif s.get("correctness") is None or s.get("completeness") is None:
            missing += 1
        else:
            passed += s["correctness"] >= CORRECT_MIN and s["completeness"] >= COMPLETE_MIN
    with_claims = len(by_key) - labels["no_claims"]
    unscored = labels["insufficient"] + labels["failed"] + labels["missing"]
    graded = len(by_key) - missing
    return {
        "answers": len(by_key),
        "correctness": dict(labels),
        "unscored_rate": round(unscored / with_claims, 4) if with_claims else None,
        "glm_pass": passed,
        "glm_graded": graded,
        "glm_missing": missing,
        "glm_pass_rate": round(passed / graded, 4) if graded else None,
    }


def read_rows(path: Path) -> list[dict]:
    return (
        [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
    )
