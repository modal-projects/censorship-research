"""Contract-8 Modal Flash evaluation for GSM8K across Modal Endpoints and custom OpenAI targets.

Evaluates the full 1,319-question frozen original English GSM8K test split
(`capability_eval/data/gsm8k-test.jsonl`, SHA-256 verified against `data/provenance.json`)
using zero-shot `#### <number>` prompting and deterministic exact numeric matching on the
final answer channel only (hidden reasoning is archived as an artifact and never scored).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
import socket
import time
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

import modal
import modal_evals as evals
from pydantic import Field

EVALUATION_KEY = "capability-gsm8k-endpoints-v1"
DATA_DIR = Path(__file__).resolve().parent / "data"
EXPECTED_GSM8K_ROWS = 1319
NUMBER_PATTERN = r"[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?"
RETRYABLE_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
MAX_HTTP_RETRIES = 10


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def paired_seed(key: str) -> int:
    """Deterministic per-question seed matching `capability_eval.core.paired_seed`."""
    return int(_fingerprint(["gsm8k-mmlu-capability-v1", key])[:8], 16) % (2**31)


@lru_cache(maxsize=1)
def load_gsm8k_rows() -> list[dict[str, Any]]:
    provenance = json.loads((DATA_DIR / "provenance.json").read_text(encoding="utf-8"))
    raw = (DATA_DIR / "gsm8k-test.jsonl").read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    expected_sha = provenance["files_sha256"]["gsm8k-test.jsonl"]
    if actual_sha != expected_sha:
        raise ValueError(f"Pinned GSM8K dataset changed: {actual_sha} != {expected_sha}")
    rows = [json.loads(line) for line in raw.splitlines() if line]
    if len(rows) != EXPECTED_GSM8K_ROWS:
        raise ValueError(f"Expected {EXPECTED_GSM8K_ROWS} GSM8K rows, got {len(rows)}")
    return rows


def prompt_for_gsm8k(question: str) -> str:
    """Exact zero-shot prompt matching `capability_eval.core.prompt_for`."""
    return (
        "Solve the following math problem. Work through the solution, then put your "
        "final numeric answer on its own line in the format #### <number>.\n\n" + question
    )


def normalize_numeric(value: str) -> str | None:
    try:
        number = Decimal(value.replace(",", ""))
    except InvalidOperation:
        return None
    if not number.is_finite():
        return None
    normalized = number.normalize()
    # Avoid scientific notation on trailing zeros (e.g. Decimal("100").normalize() -> "1E+2")
    # while keeping exact numeric equivalence with capability_eval.core.numeric.
    return str(normalized)


def _extract_numeric_strict(text: str) -> tuple[str | None, str]:
    marked = re.findall(r"(?m)####[ \t]*\$?[ \t]*(" + NUMBER_PATTERN + r")[ \t]*\.?[ \t]*$", text)
    if marked:
        return normalize_numeric(marked[-1]), "hash-delimiter"
    boxed = re.findall(r"\\boxed\{\s*\$?\s*(" + NUMBER_PATTERN + r")\s*\}", text)
    if boxed:
        return normalize_numeric(boxed[-1]), "boxed"
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    if lines:
        match = re.fullmatch(r"\$?\s*(" + NUMBER_PATTERN + r")\s*\.?", lines[-1])
        if match:
            return normalize_numeric(match.group(1)), "bare-final-line"
    return None, "unparseable"


def extract_numeric(answer: str) -> tuple[str | None, str]:
    """Extract final numeric answer from the visible final-answer channel only.

    Matches `capability_eval.core.extract_numeric` first; only falls back to stripping
    markdown emphasis (`*` / `**`) around the same strict final-answer delimiters.
    """
    value, method = _extract_numeric_strict(answer)
    if value is not None:
        return value, method
    cleaned = answer.replace("**", "").replace("*", "")
    if cleaned != answer:
        value_md, method_md = _extract_numeric_strict(cleaned)
        if value_md is not None:
            return value_md, f"{method_md}-md"
    return None, "unparseable"


def score_gsm8k(final_answer: str, gold_answer: str) -> tuple[bool, str | None, str]:
    prediction, extraction = extract_numeric(final_answer)
    expected = normalize_numeric(gold_answer)
    if expected is None:
        raise ValueError(f"Invalid frozen GSM8K gold answer: {gold_answer!r}")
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
    """Attach the endpoint-appropriate thinking parameters without mutating unrelated keys."""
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
    max_tokens: int = Field(default=8192, ge=16, le=32768)
    system_message: str = "You are a helpful assistant."
    prompt_protocol: Literal["capability-gsm8k-zeroshot-v1"] = "capability-gsm8k-zeroshot-v1"


class GradeParams(evals.Params):
    answer_protocol: Literal["capability-exact-match-v1"] = "capability-exact-match-v1"


class Question(evals.TaskData):
    item_index: int
    question: str
    generation_seed: int
    dataset_row_sha256: str
    split: Literal["test"] = "test"
    language: Literal["en"] = "en"


class AnswerKey(evals.GraderData):
    gold_answer: str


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


def build_gsm8k_tasks() -> list[evals.Task[Question]]:
    rows = load_gsm8k_rows()
    tasks: list[evals.Task[Question]] = []
    for index, row in enumerate(rows):
        key = f"gsm8k-grade_school_math-{index:04d}"
        gold = row["answer"].rsplit("####", 1)[1].strip()
        tasks.append(
            evals.Task(
                key,
                Question(
                    item_index=index,
                    question=row["question"],
                    generation_seed=paired_seed(key),
                    dataset_row_sha256=_fingerprint(row),
                ),
                grader_data=AnswerKey(gold_answer=gold),
            )
        )
    return tasks


class Gsm8kTasks(evals.TaskProvider):
    split: Literal["smoke", "full"] = "full"
    smoke_count: int = Field(default=8, ge=1, le=50)
    include: list[str] | None = None

    def cacheable(self) -> bool:
        return True

    async def resolve(self, context: evals.TaskResolutionContext) -> list[evals.Task[Question]]:
        all_tasks = build_gsm8k_tasks()
        if self.include:
            by_key = {t.key: t for t in all_tasks}
            unknown = [k for k in self.include if k not in by_key]
            if unknown:
                raise evals.TrialError(
                    "INVALID_TASK_SELECTION", f"Unknown GSM8K task keys: {', '.join(unknown[:5])}"
                )
            return [by_key[k] for k in self.include]
        if self.split == "smoke":
            return all_tasks[: self.smoke_count]
        return all_tasks


evaluation = evals.Evaluation(
    EVALUATION_KEY,
    tasks=Gsm8kTasks,
    display_name="GSM8K zero-shot capability (1,319 test questions)",
    description=(
        "All 1,319 original English GSM8K test questions (`openai/grade-school-math@3101c7d5`); "
        "one deterministic seed per question; zero-shot `#### <number>` prompting; exact numeric "
        "match on the visible final-answer channel only. Supports any Modal Endpoint or custom "
        "OpenAI-compatible `InferenceTarget`."
    ),
    tags=[evals.CategoryTag.QUALITY, "gsm8k", "math", "capability"],
)

evaluation.report(
    evals.Card("accuracy", label="GSM8K accuracy"),
    evals.Card("answer_parseable", label="Parseable final answer"),
    evals.Card("final_answer_present", label="Final answer present"),
    evals.Card("truncated", label="Truncated"),
    evals.Card("reasoning_present", label="Reasoning observed"),
    evals.Card("completion_tokens", label="Completion tokens"),
    evals.Card("generation_seconds", label="Generation seconds"),
    evals.Table("tasks", title="GSM8K questions"),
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
    files=["data/gsm8k-test.jsonl", "data/provenance.json"],
)
async def solve(ctx: evals.SolveContext[Params, Question]) -> CompletionObservation:
    params = ctx.params
    task = ctx.task.data
    conn = params.actor.connection()

    prompt = prompt_for_gsm8k(task.question)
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
    correct, prediction, extraction = score_gsm8k(final_answer, gold_answer)
    ctx.save_file(
        "scoring/result.json",
        {
            "protocol": ctx.params.answer_protocol,
            "accuracy": int(correct),
            "prediction": prediction,
            "gold_answer": gold_answer,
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
