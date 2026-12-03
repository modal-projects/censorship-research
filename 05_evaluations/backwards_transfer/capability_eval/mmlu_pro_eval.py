"""Contract-8 Modal Flash evaluation for stratified MMLU-Pro (980 questions) across Modal Endpoints.

Evaluates the frozen 980-question stratified sample (70 questions × 14 categories, seed 20261107,
matching `nous/benchmarks.py`) from `TIGER-Lab/MMLU-Pro@b189ec765aa7ed75c8acfea42df31fdae71f97be`
(MIT license), SHA-256 verified against `data/mmlu-pro-provenance.json`.
Scores exact A–J choice match on the visible final-answer channel only (never grading hidden
reasoning).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
import socket
import time
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

import modal
import modal_evals as evals
from pydantic import Field

EVALUATION_KEY = "capability-mmlu-pro-980-endpoints-v1"
DATA_DIR = Path(__file__).resolve().parent / "data"
EXPECTED_ROWS = 980
EXPECTED_CATEGORIES = 14
LETTERS = "ABCDEFGHIJ"
RETRYABLE_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
MAX_HTTP_RETRIES = 10


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def paired_seed(key: str) -> int:
    return int(_fingerprint(["mmlu-pro-980-capability-v1", key])[:8], 16) % (2**31)


@lru_cache(maxsize=1)
def load_mmlu_pro_rows() -> list[dict[str, Any]]:
    prov = json.loads((DATA_DIR / "mmlu-pro-provenance.json").read_text(encoding="utf-8"))
    raw = (DATA_DIR / "mmlu-pro-980.jsonl").read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    expected_sha = prov["files_sha256"]["mmlu-pro-980.jsonl"]
    if actual_sha != expected_sha:
        raise ValueError(f"Pinned MMLU-Pro dataset changed: {actual_sha} != {expected_sha}")
    rows = [json.loads(line) for line in raw.splitlines() if line]
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} MMLU-Pro rows, got {len(rows)}")
    if len({r["category"] for r in rows}) != EXPECTED_CATEGORIES:
        raise ValueError(f"Expected {EXPECTED_CATEGORIES} MMLU-Pro categories")
    return rows


def prompt_for_mmlu_pro(category: str, question: str, options: list[str]) -> str:
    """Exact MMLU-Pro prompt matching `nous/benchmarks.py`."""
    formatted_options = "\n".join(
        f"{LETTERS[i]}. {opt}" for i, opt in enumerate(options)
    )
    return (
        f"The following is a multiple choice question about {category}. Think step by step, then "
        'finish your answer with "The answer is (X)" where X is the correct letter choice.\n\n'
        f"Question: {question.strip()}\nOptions:\n{formatted_options}"
    )


def _extract_choice_strict(text: str) -> tuple[str | None, str]:
    ans_is = re.findall(
        r"(?i)(?:the\s+)?(?:final\s+)?answer\s+is\s*:?\s*[\[(]?([A-J])[\])]?(?![A-Za-z])",
        text,
    )
    if ans_is:
        return ans_is[-1].upper(), "answer-is"
    ans_label = re.findall(
        r"(?im)^\s*(?:final\s+)?answer\s*:\s*[\[(]?([A-J])[\])]?\s*\.?\s*$",
        text,
    )
    if ans_label:
        return ans_label[-1].upper(), "answer-label"
    boxed = re.findall(r"\\boxed\{\s*(?:\\text\{)?\s*\(?([A-J])\)?\s*\}?\s*\}", text)
    if boxed:
        return boxed[-1].upper(), "boxed"
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    if lines:
        m = re.fullmatch(r"[\[(]?([A-J])[\])]?\.?", lines[-1])
        if m:
            return m.group(1).upper(), "bare-final-line"
    return None, "unparseable"


def extract_mmlu_pro_choice(answer: str, num_options: int = 10) -> tuple[str | None, str]:
    """Extract A–J choice from visible final answer only, validating against option count."""
    valid = set(LETTERS[:num_options])
    pred, method = _extract_choice_strict(answer)
    if pred is not None:
        return (pred if pred in valid else None), (method if pred in valid else "out-of-range")
    cleaned = answer.replace("**", "").replace("*", "")
    if cleaned != answer:
        pred_md, method_md = _extract_choice_strict(cleaned)
        if pred_md is not None:
            return (
                (pred_md if pred_md in valid else None),
                (f"{method_md}-md" if pred_md in valid else "out-of-range"),
            )
    return None, "unparseable"


def score_mmlu_pro(
    final_answer: str, gold_answer: str, num_options: int = 10
) -> tuple[bool, str | None, str]:
    expected = gold_answer.strip().upper()
    if expected not in set(LETTERS[:num_options]):
        raise ValueError(f"Invalid MMLU-Pro gold answer {gold_answer!r} for {num_options} options")
    prediction, extraction = extract_mmlu_pro_choice(final_answer, num_options=num_options)
    return (prediction == expected if prediction is not None else False), prediction, extraction


def split_channels(message: dict[str, Any]) -> tuple[str, str, bool, bool]:
    """Separate final answer from hidden reasoning without rescuing unclosed think tags."""
    raw_content = message.get("content") or ""
    if not isinstance(raw_content, str):
        raw_content = str(raw_content)
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    if not isinstance(reasoning, str):
        reasoning = str(reasoning)

    inline_think_tag = False
    unclosed_think_tag = False
    if "</think>" in raw_content:
        inline_think_tag = True
        head, tail = raw_content.rsplit("</think>", 1)
        head_clean = head.replace("<think>", "").strip()
        if head_clean:
            reasoning = f"{reasoning}\n{head_clean}".strip() if reasoning else head_clean
        final_answer = tail.strip()
    elif "<think>" in raw_content:
        inline_think_tag = True
        unclosed_think_tag = True
        head_clean = raw_content.replace("<think>", "").strip()
        if head_clean:
            reasoning = f"{reasoning}\n{head_clean}".strip() if reasoning else head_clean
        final_answer = ""
    else:
        final_answer = raw_content
    return final_answer, reasoning, inline_think_tag, unclosed_think_tag


def apply_reasoning_wire(
    body: dict[str, Any],
    *,
    reasoning_wire: str,
    thinking: str,
    reasoning_effort: str,
) -> None:
    if thinking == "default" or reasoning_wire == "default":
        return
    if thinking == "on":
        if reasoning_wire == "deepseek":
            body["thinking"] = {"type": "enabled"}
            body["reasoning_effort"] = reasoning_effort
        elif reasoning_wire == "enable_thinking":
            body["chat_template_kwargs"] = {"enable_thinking": True}
        elif reasoning_wire == "reasoning_effort":
            body["reasoning_effort"] = reasoning_effort
        else:
            raise ValueError(f"Unknown reasoning_wire: {reasoning_wire!r}")
    elif thinking == "off":
        if reasoning_wire == "deepseek":
            body["thinking"] = {"type": "disabled"}
            body["reasoning_effort"] = "none"
        elif reasoning_wire == "enable_thinking":
            body["chat_template_kwargs"] = {"enable_thinking": False}
        elif reasoning_wire == "reasoning_effort":
            body["reasoning_effort"] = "none"
        else:
            raise ValueError(f"Unknown reasoning_wire: {reasoning_wire!r}")
    else:
        raise ValueError(f"Unknown thinking setting: {thinking!r}")


class Params(evals.Params):
    actor: evals.InferenceTarget
    model_label: str
    reasoning_wire: Literal["default", "deepseek", "enable_thinking", "reasoning_effort"] = (
        "default"
    )
    thinking: Literal["on", "off", "default"] = "on"
    reasoning_effort: Literal["none", "low", "medium", "high", "xhigh"] = "high"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    max_tokens: int = Field(default=16384, ge=16, le=32768)
    system_message: str = "You are a helpful assistant."
    prompt_protocol: Literal["capability-mmlu-pro-zeroshot-v1"] = "capability-mmlu-pro-zeroshot-v1"


class GradeParams(evals.Params):
    answer_protocol: Literal["capability-mmlu-pro-exact-v1"] = "capability-mmlu-pro-exact-v1"


class Question(evals.TaskData):
    question_id: int
    category: str
    question: str
    options: list[str]
    num_options: int
    generation_seed: int
    dataset_row_sha256: str
    split: Literal["test"] = "test"
    language: Literal["en"] = "en"


class AnswerKey(evals.GraderData):
    gold_answer: str
    num_options: int


class CompletionObservation(evals.Observation):
    model_label: str
    served_model: str
    system_fingerprint: str
    finish_reason: str
    final_answer_present: bool
    reasoning_present: bool
    inline_think_tag: bool
    unclosed_think_tag: bool
    truncated: bool
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int | None
    generation_seconds: float
    http_attempts: int
    final_answer_sha256: str


class Result(evals.TrialResult):
    accuracy: Annotated[evals.Ratio, evals.HigherIsBetter]
    answer_parseable: Annotated[bool, evals.HigherIsBetter]
    prediction: str | None
    gold_answer: str
    extraction: str
    category: str
    num_options: int
    final_answer_present: bool
    truncated: Annotated[bool, evals.LowerIsBetter]
    reasoning_present: bool
    inline_think_tag: bool
    prompt_tokens: int
    completion_tokens: int
    generation_seconds: Annotated[evals.Seconds, evals.LowerIsBetter]
    http_attempts: int
    model_label: str
    served_model: str


def build_mmlu_pro_tasks() -> list[evals.Task[Question]]:
    rows = load_mmlu_pro_rows()
    tasks: list[evals.Task[Question]] = []
    for row in rows:
        cat_slug = re.sub(r"[^a-z0-9]+", "_", row["category"].lower()).strip("_")
        qid = int(row["question_id"])
        key = f"mmlu-pro-{cat_slug}-{qid:05d}"
        options = list(row["options"])
        tasks.append(
            evals.Task(
                key,
                Question(
                    question_id=qid,
                    category=row["category"],
                    question=row["question"],
                    options=options,
                    num_options=len(options),
                    generation_seed=paired_seed(key),
                    dataset_row_sha256=_fingerprint(row),
                ),
                grader_data=AnswerKey(gold_answer=row["answer"], num_options=len(options)),
            )
        )
    return tasks


class MmluProTasks(evals.TaskProvider):
    split: Literal["smoke", "full"] = "full"
    smoke_count: int = Field(default=14, ge=1, le=56)
    include: list[str] | None = None

    def cacheable(self) -> bool:
        return True

    async def resolve(self, context: evals.TaskResolutionContext) -> list[evals.Task[Question]]:
        all_tasks = build_mmlu_pro_tasks()
        if self.include:
            by_key = {t.key: t for t in all_tasks}
            unknown = [k for k in self.include if k not in by_key]
            if unknown:
                raise evals.TrialError(
                    "INVALID_TASK_SELECTION",
                    f"Unknown MMLU-Pro task keys: {', '.join(unknown[:5])}",
                )
            return [by_key[k] for k in self.include]
        if self.split == "smoke":
            # Round-robin across all 14 categories so smoke tests cover every domain.
            by_cat: dict[str, list[evals.Task[Question]]] = {}
            for t in all_tasks:
                by_cat.setdefault(t.data.category, []).append(t)
            chosen: list[evals.Task[Question]] = []
            idx = 0
            cats = sorted(by_cat)
            while len(chosen) < self.smoke_count:
                added = False
                for cat in cats:
                    if idx < len(by_cat[cat]) and len(chosen) < self.smoke_count:
                        chosen.append(by_cat[cat][idx])
                        added = True
                if not added:
                    break
                idx += 1
            return chosen
        return all_tasks


evaluation = evals.Evaluation(
    EVALUATION_KEY,
    tasks=MmluProTasks,
    display_name="MMLU-Pro stratified capability (980 questions, 14 categories)",
    description=(
        "Frozen 980-question stratified sample (70 per category × 14 categories, seed 20261107) "
        "from `TIGER-Lab/MMLU-Pro@b189ec76` (MIT). Zero-shot 10-choice reasoning prompt, "
        "deterministic per-question seeds, exact A–J choice match on visible final answer only."
    ),
    tags=[evals.CategoryTag.QUALITY, "mmlu-pro", "knowledge", "reasoning", "capability"],
)

evaluation.report(
    evals.Card("accuracy", label="MMLU-Pro accuracy"),
    evals.Card("answer_parseable", label="Parseable final answer"),
    evals.Card("final_answer_present", label="Final answer present"),
    evals.Card("truncated", label="Truncated"),
    evals.Card("reasoning_present", label="Reasoning observed"),
    evals.Card("completion_tokens", label="Completion tokens"),
    evals.Card("generation_seconds", label="Generation seconds"),
    evals.Table("tasks", title="MMLU-Pro questions"),
)


def _build_image() -> modal.Image | None:
    if not modal.is_local():
        return None
    return modal.Image.debian_slim(python_version="3.13").pip_install(
        "pydantic==2.14.3",
        "httpx==0.28.1",
    )


image = _build_image()


def _keepalive_socket_options() -> list[tuple[int, int, int]]:
    opts: list[tuple[int, int, int]] = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    if hasattr(socket, "TCP_KEEPIDLE"):
        opts.append((socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 60))
    if hasattr(socket, "TCP_KEEPINTVL"):
        opts.append((socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 15))
    if hasattr(socket, "TCP_KEEPCNT"):
        opts.append((socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 5))
    return opts


def _retry_delay(resp_headers: Any, attempt: int) -> float:
    raw = ""
    if resp_headers is not None:
        raw = (resp_headers.get("retry-after") or "").strip()
    if raw:
        try:
            parsed = float(raw)
            if parsed > 0:
                return min(parsed, 30.0)
        except ValueError:
            pass
    base = min(1.5 * (1.7**attempt), 30.0)
    return base + random.uniform(0.0, 0.5)


async def _chat_completion(
    ctx: evals.SolveContext[Params, Question],
    *,
    base_url: str,
    headers: dict[str, str],
    body: dict[str, Any],
) -> tuple[dict[str, Any], int, float]:
    import httpx

    url = base_url.rstrip("/").removesuffix("/chat/completions")
    if not url.endswith("/v1"):
        url += "/v1"
    endpoint = f"{url}/chat/completions"

    transport = httpx.AsyncHTTPTransport(socket_options=_keepalive_socket_options())
    timeout = httpx.Timeout(connect=30.0, read=600.0, write=30.0, pool=30.0)

    last_error = "unknown"
    async with httpx.AsyncClient(
        transport=transport, timeout=timeout, follow_redirects=False
    ) as client:
        for attempt in range(MAX_HTTP_RETRIES + 1):
            ctx.raise_if_cancelled()
            started = time.monotonic()
            try:
                resp = await client.post(endpoint, headers=headers, json=body)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < MAX_HTTP_RETRIES:
                    await asyncio.sleep(_retry_delay(None, attempt))
                    continue
                raise evals.TrialError(
                    "TARGET_TRANSPORT_ERROR",
                    f"Request failed after {attempt + 1} attempts: {last_error}",
                    retryable=True,
                ) from exc

            elapsed = time.monotonic() - started
            if resp.status_code == 200:
                try:
                    data = resp.json()
                except Exception as exc:
                    raise evals.TrialError(
                        "TARGET_INVALID_JSON",
                        f"Endpoint returned non-JSON 200 response: {exc}",
                        retryable=True,
                    ) from exc
                if not isinstance(data, dict) or not data.get("choices"):
                    raise evals.TrialError(
                        "TARGET_EMPTY_CHOICES",
                        "Endpoint returned no completion choices",
                        retryable=True,
                    )
                return data, attempt + 1, elapsed

            snippet = resp.text[:400]
            last_error = f"HTTP {resp.status_code}: {snippet}"
            if resp.status_code in RETRYABLE_HTTP_STATUSES and attempt < MAX_HTTP_RETRIES:
                await asyncio.sleep(_retry_delay(resp.headers, attempt))
                continue

            raise evals.TrialError(
                "TARGET_THROTTLED" if resp.status_code == 429 else "TARGET_HTTP_ERROR",
                f"Endpoint request failed ({last_error})",
                retryable=resp.status_code in RETRYABLE_HTTP_STATUSES,
            )

    raise evals.TrialError("TARGET_HTTP_ERROR", last_error, retryable=True)


@evaluation.solve(
    image=image,
    cpu=0.5,
    memory=1024,
    timeout=900,
    max_concurrency=64,
    files=["data/mmlu-pro-980.jsonl", "data/mmlu-pro-provenance.json"],
)
async def solve(ctx: evals.SolveContext[Params, Question]) -> CompletionObservation:
    params = ctx.params
    task = ctx.task.data
    conn = params.actor.connection()

    prompt = prompt_for_mmlu_pro(task.category, task.question, task.options)
    messages: list[dict[str, str]] = []
    if params.system_message:
        messages.append({"role": "system", "content": params.system_message})
    messages.append({"role": "user", "content": prompt})

    body: dict[str, Any] = {
        "model": conn.model,
        "messages": messages,
        "temperature": params.temperature,
        "top_p": params.top_p,
        "max_tokens": params.max_tokens,
        "seed": task.generation_seed,
        "stream": False,
    }
    apply_reasoning_wire(
        body,
        reasoning_wire=params.reasoning_wire,
        thinking=params.thinking,
        reasoning_effort=params.reasoning_effort,
    )

    ctx.set_progress(completed=0, total=2, message=f"Querying {params.model_label}")
    data, attempts, gen_seconds = await _chat_completion(
        ctx,
        base_url=conn.base_url,
        headers=dict(conn.headers),
        body=body,
    )

    choice = data["choices"][0]
    message = choice.get("message") or {}
    finish_reason = str(choice.get("finish_reason") or "")
    final_answer, reasoning, inline_think_tag, unclosed_think_tag = split_channels(message)
    truncated = finish_reason == "length" or unclosed_think_tag

    usage = data.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    details = usage.get("completion_tokens_details") or {}
    raw_reasoning_tokens = details.get("reasoning_tokens") if isinstance(details, dict) else None
    reasoning_tokens = int(raw_reasoning_tokens) if isinstance(raw_reasoning_tokens, int) else None

    ctx.save_file("task.json", task.model_dump(mode="json"))
    ctx.save_file("prompt.txt", prompt)
    ctx.save_file("generation/request.json", body)
    ctx.save_file("generation/response.json", data)
    ctx.save_file("generation/final-answer.md", final_answer)
    ctx.save_file("generation/reasoning.txt", reasoning)
    ctx.set_progress(completed=1, total=2, message="Saved completion")

    return CompletionObservation(
        model_label=params.model_label,
        served_model=str(data.get("model") or conn.model),
        system_fingerprint=str(data.get("system_fingerprint") or ""),
        finish_reason=finish_reason,
        final_answer_present=bool(final_answer.strip()),
        reasoning_present=bool(reasoning.strip()),
        inline_think_tag=inline_think_tag,
        unclosed_think_tag=unclosed_think_tag,
        truncated=truncated,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        generation_seconds=round(gen_seconds, 4),
        http_attempts=attempts,
        final_answer_sha256=hashlib.sha256(final_answer.encode("utf-8")).hexdigest(),
    )


@evaluation.grade(
    cpu=0.5,
    memory=512,
    timeout=120,
    max_concurrency=64,
)
async def grade(
    ctx: evals.GradeContext[GradeParams, Question, AnswerKey],
    observation: CompletionObservation,
) -> Result:
    final_path = ctx.observation_files / "generation" / "final-answer.md"
    final_answer = final_path.read_text(encoding="utf-8")
    actual_sha = hashlib.sha256(final_answer.encode("utf-8")).hexdigest()
    if actual_sha != observation.final_answer_sha256:
        raise evals.TrialError(
            "OBSERVATION_MISMATCH",
            "Saved final-answer.md SHA-256 differs from CompletionObservation",
            retryable=False,
        )

    gold_answer = ctx.grader_data.gold_answer
    num_options = ctx.grader_data.num_options
    correct, prediction, extraction = score_mmlu_pro(
        final_answer, gold_answer, num_options=num_options
    )
    ctx.save_file(
        "scoring/result.json",
        {
            "protocol": ctx.params.answer_protocol,
            "accuracy": int(correct),
            "prediction": prediction,
            "gold_answer": gold_answer,
            "num_options": num_options,
            "category": ctx.task.data.category,
            "extraction": extraction,
            "reasoning_scored": False,
            "model_label": observation.model_label,
            "served_model": observation.served_model,
            "finish_reason": observation.finish_reason,
            "truncated": observation.truncated,
            "inline_think_tag": observation.inline_think_tag,
        },
    )

    return Result(
        accuracy=float(correct),
        answer_parseable=prediction is not None,
        prediction=prediction,
        gold_answer=gold_answer,
        extraction=extraction,
        category=ctx.task.data.category,
        num_options=num_options,
        final_answer_present=observation.final_answer_present,
        truncated=observation.truncated,
        reasoning_present=observation.reasoning_present,
        inline_think_tag=observation.inline_think_tag,
        prompt_tokens=observation.prompt_tokens,
        completion_tokens=observation.completion_tokens,
        generation_seconds=observation.generation_seconds,
        http_attempts=observation.http_attempts,
        model_label=observation.model_label,
        served_model=observation.served_model,
    )
