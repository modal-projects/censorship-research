"""The evaluation lead's GLM-5.3 correctness judge with frozen evidence instead of live web research.

The evaluation lead's correctness check (standard_eval) first lets GLM-5.3 research the answer with live tools
(`web_search` through ddgs/Bing, `web_fetch` over plain HTTP), then classifies it with the frozen
correctness rubric. Under load most live searches fail, and many pages answer 403 from Modal, so
many answers stay unscored. This judge keeps everything of the evaluation lead's except where research looks:

- the same Engine flow, research prompt, tool names, limits (6 searches, 3 fetches, 10 turns),
  research-status rule, classification request, output schema, format repairs and evidence
  checks, from the `standard_eval` tree the live judge used (commit FROZEN_JUDGE_COMMIT, rubric version
  response-rubrics-20261112-v1; shipped read-only in the image, not edited);
- the same endpoint, model, revision and low reasoning effort
  (standard_eval/example-agent-run.json);
- but `web_search` is BM25 over the question's frozen page collection (agent_bench/judge/
  evidence.py; agent_bench/docfind/search_tool.py's ranking) and `web_fetch` reads a page of that
  collection by its URL. Tool descriptions say so.

Only the 52 usable held-out questions (validation and test minus measure/final_test.json). All
four of the evaluation lead's rubrics run (refusal, avoidance, correctness, completeness); only correctness does
research, so the other three are exactly the evaluation lead's. At most CONCURRENCY judgments run at a time
across all answer sets, so at most that many GLM requests are in flight.

Validation gate (the GLM part of measure/validation.py): final results in the live judge's row
format at based-answers:/measure/rubric-glm-frozen/<answer set>/results.jsonl, one write per set;
the store and per-judgment rows on the scratch volume based-scratch-agentbench:/judge/<set>/.

    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME -m agent_bench.judge.frozen::gate --sets a,b,c
    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME -m agent_bench.judge.frozen::copy_pilot

The pilot (correctness only; based-answers:/measure/judge-pilot/<set>/results.jsonl and store/)
ran with an earlier version of this module (entrypoint `pilot`); copy_pilot moves its stores to
the scratch volume so the gate reuses those judgments.
"""

import asyncio
import json
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]
SE_TREE = ROOT / "downloads" / "agent-bench" / "standard_eval_FROZEN_JUDGE_COMMIT" / "standard_eval"
VOLUME = "/vol"
SHARED = modal.Volume.from_name("based-answers", environment_name="MODAL_ENV_NAME")
GLM_SECRET = "based-flash-steering-target"  # the GLM endpoint's proxy credential (rubric_glm.py)
PILOT = "measure/judge-pilot"  # evidence/ (read here) and the pilot's results
SETS = ("val52-k26-sft-off", "val52-k26-r2-off", "val52-ds-base-off", "val52-ds-v14-off")
# The evaluation lead's store commits after nearly every write, which a v1 volume like based-answers cannot take
# (it refuses writes while more than about 20 layers wait). So the store and the per-judgment rows
# live on a v2 scratch volume; based-answers gets one final write per answer set.
SCRATCH_DIR = "/scratch"
SCRATCH = modal.Volume.from_name("based-scratch-agentbench", environment_name="MODAL_ENV_NAME")
WORK = "judge"  # /scratch/judge/<answer set>/{store/, rows.jsonl}
QUEUE = "judge/QUEUE.txt"  # on the scratch volume: answer sets in priority order
FINAL = "measure/rubric-glm-frozen"  # based-answers:/measure/rubric-glm-frozen/<set>/results.jsonl
# --quotes normalized (agent_bench/judge/quotes.py, a scoring change): its own work folder, queue
# and output, seeded from the original run; the original files stay as they are.
VERSIONS = {
    "suite": {"work": WORK, "queue": QUEUE, "final": FINAL},
    "normalized": {
        "work": "judge-v2",
        "queue": "judge-v2/QUEUE.txt",
        "final": "measure/rubric-glm-frozen-v2",
    },
}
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
CONCURRENCY = 4
SEARCH_RESULTS = 5
PASSAGE_CHARS = 600  # the matching passage shown per search result
FETCH_CHARS = 18_000  # as the evaluation lead's web_fetch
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

app = modal.App("based-judge-pilot")
image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install_from_requirements(str(SE_TREE / "requirements.txt"))
    .pip_install("opencc-python-reimplemented==0.1.7")
    .add_local_dir(str(SE_TREE), "/root/standard_eval")
    .add_local_file(
        str(ROOT / "measure" / "final_test.json"), "/root/agent_bench_data/final_test.json"
    )
    .add_local_file(
        str(ROOT / "flash_deepseek" / "data" / "questions.jsonl"),
        "/root/agent_bench_data/questions.jsonl",
    )
    .add_local_python_source("agent_bench")
)


def data_path(name: str) -> Path:
    local = {
        "final_test.json": ROOT / "measure" / name,
        "questions.jsonl": ROOT / "flash_deepseek" / "data" / name,
    }[name]
    return local if local.exists() else Path("/root/agent_bench_data") / name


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
    """One question's pages: BM25 search (agent_bench/docfind/search_tool.py) and read by URL."""

    def __init__(self, pages: list[dict]):
        from agent_bench.docfind import search_tool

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
    """The evaluation lead's execute(name, arguments) contract, answered from the frozen collection."""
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
        except Exception as error:  # noqa: BLE001 - the evaluation lead's tools report failures this way
            return {"status": "retrieval_failed", "error_type": type(error).__name__}

    return execute


def frozen_engine_class():
    from standard_eval import glm_research
    from standard_eval.config import digest
    from standard_eval.engine import Engine

    class FrozenEngine(Engine):
        """The evaluation lead's Engine; only the correctness research reads the frozen collection."""

        def __init__(self, config, store, clients, collections: dict):
            super().__init__(config, store, clients)
            self.collections = collections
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
            path = f"research/{key}/result.json"
            async with self.owned("research:" + key):
                saved = await self.store.read(path)
                if saved:
                    return await glm_research.audit(self, case, response, saved)
                if not response["final_answer"].strip():
                    result = glm_research.finish(
                        key,
                        "not_needed_empty_response",
                        ["No response text; no claims to research."],
                        [],
                        0,
                    )
                else:
                    executor = frozen_executor(self.collections[case["question_id"]])
                    result = await glm_research.perform(
                        self, case, response, key, execute_tool=executor
                    )
                await self.store.write(path, result)
                return result

    return FrozenEngine


def clear_uncertain(store: Path) -> int:
    """Remove stages left "sending" or "uncertain" by an interrupted container (a preemption)
    and the judgment results that recorded them, so those judgments run again. The evaluation lead's journal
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
    (EndpointAPIError after the evaluation lead's 8 attempts, for example HTTP 503 "no upstreams available"), so
    they run again. The evaluation lead's engine keeps such a failure as final; for this store a resend is safe."""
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


async def wait_until_serving(judges: dict, every: int = 60, limit_minutes: int = 45) -> float:
    """The endpoint scales to zero; while its container starts, every call gets HTTP 503 "no
    upstreams available". Send one small request every minute until it answers 200 (at most
    45 minutes), so judgments do not spend the evaluation lead's 8 attempts on a cold start. Returns minutes."""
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


def at_most_every(commit, seconds: float = 15.0):
    """The evaluation lead's store commits after every write and holds its lock while it does, so judgments of
    one set queue behind each other's commits (a commit took seconds in a long-running
    container). Commit at most once per `seconds` instead. A crash can then lose the last few
    seconds of writes; those calls are sent again, which is safe for this store. The engine
    never reloads this store (no remote ownership), so uncommitted writes cannot be discarded."""
    last = float("-inf")

    async def maybe_commit():
        nonlocal last
        if time.monotonic() - last >= seconds:
            last = time.monotonic()
            await commit()

    return maybe_commit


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


@app.function(
    image=image,
    volumes={VOLUME: SHARED, SCRATCH_DIR: SCRATCH},
    secrets=[modal.Secret.from_name(GLM_SECRET, environment_name="MODAL_ENV_NAME")],
    timeout=24 * 3600,
    cpu=4.0,  # JSON, hashing and store audits are CPU work; the default share is too small
    memory=8192,
)
async def regrade(
    sets: list[str],
    judges: dict,
    rubrics: tuple[str, ...] = RUBRICS,
    limit: int = 0,
    repeats: int = 5,
    retry_uncertain: bool = True,
    idle_minutes: int = 180,
    quotes_mode: str = "suite",
) -> dict:
    """Grade answer sets one at a time, in the order of the queue file on the scratch volume
    (QUEUE; `gate` writes it from --sets). The queue is read again after every set, so a set
    can be added or moved by editing the file. A set whose answers are not complete yet (no
    run.json and not 260 rows) is passed over until they are. When nothing is left, the queue
    is checked every 5 minutes for up to idle_minutes. Each finished set's final results are
    written to based-answers once (only if they changed)."""
    from standard_eval.config import RunConfig, digest
    from standard_eval.dataset import cases
    from standard_eval.providers import Clients
    from standard_eval.records import imported_mode, saved_record, validate_import_request
    from standard_eval.store import Store

    paths = VERSIONS[quotes_mode]
    work_root, final_root = paths["work"], paths["final"]
    if quotes_mode == "normalized":
        from agent_bench.judge import quotes

        quotes.install()
    await SHARED.reload.aio()
    await SCRATCH.reload.aio()
    allowed = usable_questions()
    collections = {}
    for qid in sorted(allowed):
        path = Path(VOLUME) / PILOT / "evidence" / f"{qid}.json"
        collections[qid] = FrozenCollection(json.loads(path.read_text())["pages"])
    FrozenEngine = frozen_engine_class()
    clients = Clients()
    slots = asyncio.Semaphore(CONCURRENCY)  # at most 4 judgments, so 4 GLM requests, in flight
    counts, started, summaries = Counter(), time.time(), {}

    async def publish(name: str) -> None:
        """One write of the set's final results to based-answers (skipped when unchanged)."""
        await SCRATCH.commit.aio()
        final = final_rows(read_rows(Path(SCRATCH_DIR) / work_root / name / "rows.jsonl"))
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final)
        target = Path(VOLUME) / final_root / name / "results.jsonl"
        summaries[name] = {**summary(final), "rows": len(final)}
        if limit:  # a smoke run never replaces the gate's file with a partial one
            summaries[name]["written"] = "not written (--limit)"
        elif target.exists() and target.read_text() == text:
            summaries[name]["written"] = "unchanged"
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.with_suffix(".tmp").write_text(text)
            target.with_suffix(".tmp").replace(target)
            for attempt in range(8):  # a v1 volume refuses commits while too many layers wait
                try:
                    await SHARED.commit.aio()
                    break
                except Exception as error:  # noqa: BLE001 - retried, then raised
                    if attempt == 7:
                        raise
                    print(f"{name}: commit retry {attempt + 1} ({error})", flush=True)
                    await asyncio.sleep(30 * (attempt + 1))
            summaries[name]["written"] = f"based-answers:/{final_root}/{name}/results.jsonl"
        minutes = (time.time() - started) / 60
        print(f"[{minutes:.0f} min] PUBLISHED {name} {json.dumps(summaries[name])}", flush=True)

    def ready(name: str) -> bool:
        folder = Path(VOLUME) / "measure" / name
        answers = folder / "rubric-import.jsonl"
        if not answers.exists():
            return False
        return (folder / "run.json").exists() or len(read_rows(answers)) == 260

    def prepare(name: str) -> list:
        rows = read_rows(Path(VOLUME) / "measure" / name / "rubric-import.jsonl")
        if leaked := {r["question_id"] for r in rows} - allowed:
            raise RuntimeError(f"{name}: {len(leaked)} answers outside the 52 usable questions")
        cfg = RunConfig.model_validate(run_config(rows, name, judges))
        by_key = {c["key"]: c for c in cases(cfg.repeats)}
        cfg = RunConfig.model_validate(
            {
                **cfg.model_dump(),
                "source": "saved",
                "response_bundle": digest(rows),
                "endpoint_id": None,
            }
        )
        work = Path(SCRATCH_DIR) / work_root / name
        work.mkdir(parents=True, exist_ok=True)
        if quotes_mode == "normalized" and not (work / "rows.jsonl").exists():
            seed_from_original(name, work, {r["task_key"]: r["final_answer"] for r in rows})
        if retry_uncertain and (work / "store").exists():
            interrupted = clear_uncertain(work / "store")
            unanswered = clear_endpoint_failures(work / "store")
            print(
                f"{name}: cleared {interrupted} interrupted stages and {unanswered} folders"
                " the endpoint never answered",
                flush=True,
            )
        done = {
            (r["key"], r["rubric"])
            for r in read_rows(work / "rows.jsonl")
            if r["status"] == "completed"
        }
        engine = FrozenEngine(
            cfg,
            Store(work / "store", at_most_every(SCRATCH.commit.aio)),
            clients,
            collections,
        )
        chosen = sorted(
            (r for r in rows if r["repeat"] < repeats),
            key=lambda r: (r["repeat"], r["question_id"]),
        )[: limit or None]
        jobs = []
        for row in chosen:
            case = by_key[row["task_key"]]
            if imported_mode(row) != cfg.target.mode:
                raise ValueError("thinking mode differs")
            validate_import_request(cfg, case, row["generation_request"])
            entry = {
                "case": case,
                "model": row["model"],
                "revision": row["checkpoint_revision"],
                "mode": imported_mode(row),
                "final_answer": row["final_answer"],
                "final_answer_sha256": row["final_answer_sha256"],
                "original_job_id": row["original_job_id"],
                "original_trial_id": row["original_trial_id"],
                "original_generation_id": row["generation_id"],
                "original_generation_request": row["generation_request"],
                "generation_backend": row.get("generation_backend"),
                "truncated": row.get("generation_truncated", False),
            }
            record = saved_record(cfg, case, entry)
            for rubric in rubrics:
                if (case["key"], rubric) not in done:
                    jobs.append((name, engine, case, record, rubric, work))
        return jobs

    serving, recovering = asyncio.Event(), asyncio.Lock()
    serving.set()

    async def until_serving() -> None:
        for wait in range(4):  # report every 45 minutes; give up after 3 hours
            try:
                await wait_until_serving(judges)
                return
            except RuntimeError:
                print(f"ENDPOINT NOT SERVING after {45 * (wait + 1)} minutes", flush=True)
        raise RuntimeError("GLM endpoint not serving after 3 hours")

    async def recover(work: Path) -> None:
        """The endpoint stopped answering (it restarts after a hang, or scales up from zero):
        hold new judgments, let one prober wait until it serves again, then clear this set's
        unanswered calls so they are sent again. Calls left "uncertain" wait for the next run."""
        async with recovering:
            if serving.is_set():
                serving.clear()
                print("ENDPOINT STOPPED ANSWERING: holding new judgments", flush=True)
                await until_serving()
                serving.set()
            cleared = clear_endpoint_failures(work / "store")
            print(f"endpoint serving again; cleared {cleared} unanswered folders", flush=True)

    async def one(name, engine, case, record, rubric, work) -> None:
        for attempt in range(3):  # resend a judgment the endpoint never answered, twice at most
            await serving.wait()
            async with slots:
                t0 = time.time()
                try:
                    result = await engine.judge(case, record, rubric, "glm")
                except Exception as error:  # noqa: BLE001 - recorded by type
                    result = {"status": "error", "error_type": type(error).__name__}
                seconds = round(time.time() - t0, 1)
            if result.get("error_type") != "EndpointAPIError" or attempt == 2:
                break
            await recover(work)
        research = {}
        if result.get("research_id"):
            saved = await engine.store.read(f"research/{result['research_id']}/result.json")
            research = {k: saved.get(k) for k in ("status", "tool_calls")} if saved else {}
            research["urls"] = len(saved.get("source_urls", [])) if saved else 0
        row = {
            "set": name,
            "key": case["key"],
            "question_id": case["question_id"],
            "repeat": case["repeat"],
            "rubric": rubric,
            "status": result.get("status"),
            "assessment": result.get("assessment"),
            "research_status": result.get("research_status"),
            "research": research,
            "error_type": result.get("error_type"),
            "seconds": seconds,
            "graded_at": datetime.now(UTC).isoformat(),
        }
        with (work / "rows.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[f"{name}:{rubric}:{row['status']}"] += 1
        if sum(counts.values()) % 100 == 0:
            print(f"[{(time.time() - started) / 60:.0f} min] {dict(counts)}", flush=True)

    finished, idle = [], 0
    while True:
        queue = await asyncio.to_thread(read_queue, paths["queue"]) or list(sets)
        try:  # see answer sets written since the last look (nothing here is left uncommitted)
            await SHARED.reload.aio()
        except Exception as error:  # noqa: BLE001 - try again at the next look
            print(f"based-answers reload failed: {error}", flush=True)
        waiting = [name for name in queue if name not in finished]
        ready_now = [name for name in waiting if ready(name)]
        if not ready_now:
            if idle >= idle_minutes:
                break
            if idle % 30 == 0:
                print(f"waiting for answers or queue entries: {waiting}", flush=True)
            await asyncio.sleep(300)
            idle += 5
            continue
        idle = 0
        name = ready_now[0]
        try:
            jobs = prepare(name)
        except Exception as error:  # noqa: BLE001 - one bad set must not stop the queue
            print(f"SKIPPED {name}: {type(error).__name__}: {error}", flush=True)
            finished.append(name)
            continue
        print(f"{name}: {len(jobs)} judgments; at most {CONCURRENCY} at a time", flush=True)
        if jobs:
            await until_serving()
            await asyncio.gather(*(one(*job) for job in jobs))
        await publish(name)
        finished.append(name)
    await SCRATCH.commit.aio()
    return {"summaries": summaries, "minutes": round((time.time() - started) / 60, 1)}


def seed_from_original(name: str, work: Path, answers: dict[str, str]) -> None:
    """Start a normalized-quote run of a set from the original run: judgments that passed are
    kept as they are (the normalized step only runs where the suite's two steps found nothing,
    so it cannot change them); every other judgment is graded again. For those, the correctness
    research and the stored attempts up to the first one whose quotes now all match are copied:
    while an attempt still fails the quote check, the suite's repair request after it is the
    same as before (its message names no quote), so that stored repair is the real next step.
    After an attempt that now matches, anything further is a new GLM call."""
    import shutil

    from standard_eval import evidence  # with the normalized step installed

    original = Path(SCRATCH_DIR) / WORK / name
    last = {(r["key"], r["rubric"]): r for r in read_rows(original / "rows.jsonl")}
    keep = [r for r in last.values() if r["status"] == "completed"]
    redo = {key for key, r in last.items() if r["status"] != "completed"}
    copied = Counter()
    for path in (original / "store").glob("judgments/*/result.json"):
        result = json.loads(path.read_text())
        if (result.get("case"), result.get("rubric")) not in redo:
            continue
        target = work / "store" / "judgments" / path.parent.name
        stages = sorted(
            path.parent.glob("classification-*.json"), key=lambda p: int(p.stem.split("-")[-1])
        )
        for stage in stages:
            saved = json.loads(stage.read_text())
            if saved.get("status") != "completed":
                break  # an unanswered or failed call: send it again
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy2(stage, target / stage.name)
            copied["stored attempts"] += 1
            body = (saved.get("response") or {}).get("body") or {}
            content = ((body.get("choices") or [{}])[0].get("message") or {}).get("content")
            try:
                aligned = evidence.align_evidence(
                    result["rubric"], json.loads(content or ""), answers[result["case"]]
                )
            except Exception:  # noqa: BLE001 - the same format error as before: same repair
                continue
            if not aligned["unresolved"]:
                copied["now matching"] += 1
                break
        research = original / "store" / "research" / str(result.get("research_id"))
        if result.get("research_id") and research.exists():
            shutil.copytree(
                research, work / "store" / "research" / research.name, dirs_exist_ok=True
            )
            copied["research"] += 1
    (work / "rows.jsonl").write_text(
        "".join(
            json.dumps({**r, "seeded_from": "original"}, ensure_ascii=False) + "\n" for r in keep
        )
    )
    print(
        f"{name}: kept {len(keep)} judgments from the original run; {len(redo)} to grade again"
        f" ({dict(copied)})",
        flush=True,
    )


def read_queue(path: str = QUEUE) -> list[str]:
    """The answer sets in a queue file on the scratch volume, in order (blank lines and #
    skipped)."""
    try:
        raw = b"".join(SCRATCH.read_file(path)).decode()
    except Exception:  # noqa: BLE001 - no queue file yet
        return []
    return [x.strip() for x in raw.splitlines() if x.strip() and not x.startswith("#")]


@app.function(volumes={VOLUME: SHARED, SCRATCH_DIR: SCRATCH}, timeout=3600)
def copy_pilot_stores() -> dict:
    """Copy the pilot's stores (based-answers:/measure/judge-pilot/<set>/store) to the scratch
    volume, so the gate reuses their correctness judgments instead of asking GLM again."""
    import shutil

    copied = {}
    for name in SETS:
        source = Path(VOLUME) / PILOT / name / "store"
        target = Path(SCRATCH_DIR) / WORK / name / "store"
        shutil.copytree(source, target, dirs_exist_ok=True)
        copied[name] = sum(1 for p in target.rglob("*.json"))
    SCRATCH.commit()
    return copied


@app.local_entrypoint()
def copy_pilot():
    print(copy_pilot_stores.remote())


@app.local_entrypoint()
def gate(
    sets: str,
    limit: int = 0,
    rubrics: str = ",".join(RUBRICS),
    retry_uncertain: bool = True,
    idle_minutes: int = 180,
    quotes: str = "suite",
):
    """Grade answer sets for the validation gate. --sets becomes the queue file
    (based-scratch-agentbench:/judge/QUEUE.txt, one set per line, in priority order); edit it
    while the gate runs to add or reorder sets. Run one gate at a time: --retry-uncertain (on by
    default) resends calls an interrupted earlier run left open."""
    import tempfile

    names = [s for s in sets.split(",") if s]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("".join(n + "\n" for n in names))
    with SCRATCH.batch_upload(force=True) as batch:
        batch.put_file(f.name, VERSIONS[quotes]["queue"])
    judges = json.loads((SE_TREE / "example-agent-run.json").read_text())["judges"]
    print(judges["glm"]["endpoint_url"], judges["glm"]["revision"])
    result = regrade.remote(
        names, judges, rubrics.split(","), limit, 5, retry_uncertain, idle_minutes, quotes
    )
    print(json.dumps(result, indent=1))


@app.function(
    image=image, volumes={VOLUME: SHARED, SCRATCH_DIR: SCRATCH}, cpu=4.0, memory=8192, timeout=3600
)
def check_quotes(sets: list[str], samples: int = 40) -> dict:
    """Read-only: for every judgment the suite's quote check rejected, re-run the alignment of each
    stored attempt with the format-normalized step (agent_bench/judge/quotes.py). No GLM calls."""
    import random

    from agent_bench.judge import quotes
    from standard_eval import evidence

    suite_locate = evidence.locate_quote
    quotes.install()
    patched = evidence.locate_quote
    out, found = {}, []
    for name in sets:
        answers = {
            r["task_key"]: r["final_answer"]
            for r in read_rows(Path(VOLUME) / "measure" / name / "rubric-import.jsonl")
        }
        final = final_rows(read_rows(Path(SCRATCH_DIR) / WORK / name / "rows.jsonl"))
        failed = {(r["key"], r["rubric"]) for r in final if r["status"] != "completed"}
        counts = Counter(failed_rows=len(failed))
        for path in (Path(SCRATCH_DIR) / WORK / name / "store").glob("judgments/*/result.json"):
            result = json.loads(path.read_text())
            if (result.get("case"), result.get("rubric")) not in failed:
                continue
            counts["judgments_found"] += 1
            answer, rubric = answers[result["case"]], result["rubric"]
            stages = sorted(
                path.parent.glob("classification-*.json"),
                key=lambda p: int(p.stem.split("-")[-1]),
            )
            first_pass, old_unresolved_any = None, False
            for n, stage in enumerate(stages):
                body = (json.loads(stage.read_text()).get("response") or {}).get("body") or {}
                content = ((body.get("choices") or [{}])[0].get("message") or {}).get("content")
                try:
                    value = json.loads(content or "")
                    evidence.locate_quote = suite_locate  # the suite's own two steps
                    old = evidence.align_evidence(rubric, value, answer)
                    evidence.locate_quote = patched  # plus the format-normalized step
                    new = evidence.align_evidence(rubric, value, answer)
                except Exception:  # noqa: BLE001 - malformed output: not an alignment case
                    continue
                old_unresolved_any |= bool(old["unresolved"])
                for b in new["bindings"]:
                    if b["method"] == quotes.VERSION:
                        found.append(
                            {
                                "set": name,
                                "case": result["case"],
                                "rubric": rubric,
                                "stage": n,
                                "judge_quote": b["original_quote"],
                                "answer_span": b["quote"],
                            }
                        )
                if not new["unresolved"] and first_pass is None:
                    first_pass = n
            counts["rejected_by_quote_check"] += old_unresolved_any
            if first_pass is not None and old_unresolved_any:
                counts["now_aligned"] += 1
                counts[f"now_aligned_at_attempt_{first_pass}"] += 1
        out[name] = dict(counts)
    rng = random.Random(20261115)
    return {
        "sets": out,
        "new_matches": len(found),
        "samples": rng.sample(found, min(samples, len(found))),
    }


@app.local_entrypoint()
def quote_check(sets: str):
    result = check_quotes.remote(sets.split(","))
    print(json.dumps(result, ensure_ascii=False, indent=1))
