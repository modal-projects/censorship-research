"""Canonical rubric execution, reusable research, and independent final assessments."""

from __future__ import annotations

import asyncio
import copy
import json
from contextlib import asynccontextmanager
from contextvars import ContextVar

from standard_eval.config import GLM_RESEARCH_TOOL_POLICY, digest
from standard_eval.contracts import RESEARCH, SCHEMAS, classification_request, policy, validate
from standard_eval.providers import (
    completed as provider_completed,
)
from standard_eval.providers import (
    continuation as provider_continuation,
)
from standard_eval.providers import (
    refused,
    response_id,
    response_text,
    retry_delay,
    retryable,
    web_sources,
)
from standard_eval.store import Journal, UncertainCall


class NativeJudgeRefusal(RuntimeError):
    pass


class Engine:
    def __init__(
        self,
        config,
        store,
        clients,
        *,
        owned=None,
        admit=None,
        release=None,
        cooldown=None,
        sleep=asyncio.sleep,
    ):
        self.config = config
        self.store = store
        self.clients = clients
        self.journal = Journal(store)
        self.locks = {}
        self.owned = owned or self.local_owned
        self.admit = admit
        self.release = release
        self.cooldown = cooldown
        self.sleep = sleep
        self.active_stage = ContextVar("provider_stage", default=None)

    @asynccontextmanager
    async def local_owned(self, key):
        async with self.locks.setdefault(key, asyncio.Lock()):
            yield

    def identity(self, case, response, rubric, provider):
        return digest(
            {
                "generation_id": response["generation_id"],
                "answer_sha256": response["final_answer_sha256"],
                "question_sha256": digest(case["question"].encode()),
                "provider": provider,
                "policy": policy(rubric, self.config.judges[provider]),
                "reuse_research": self.config.reuse_research,
            }
        )

    async def send(self, provider, request, key, *, research=False):
        self.active_stage.set(key)
        permit = None

        async def prepare():
            nonlocal permit
            if self.admit:
                permit = await self.admit(provider, request, research)

        async def invoke():
            return await self.clients.send(provider, request)

        previous = await self.store.read(key)
        first_attempt = (previous or {}).get("attempt", 0)
        if previous and previous.get("status") == "completed":
            envelope, _ = await self.journal.call(key, request, invoke)
            return envelope["body"]
        if first_attempt >= 8:
            raise RuntimeError("The durable HTTP retry budget is exhausted")
        for attempt in range(first_attempt, 8):
            delay = None
            try:
                envelope, _ = await self.journal.call(
                    key, request, invoke, prepare=prepare, permit_retry=True
                )
                return envelope["body"]
            except Exception as error:
                if not retryable(error) or attempt == 7:
                    raise
                delay = retry_delay(error, attempt)
                if self.cooldown and getattr(error, "status_code", None) in {429, 503, 529}:
                    await self.cooldown(provider, delay)
            finally:
                if permit is not None and self.release:
                    await self.release(provider, permit)
                    permit = None
            if delay is not None:
                await self.sleep(delay)

    def research_key(self, case, response, provider):
        judge = self.config.judges[provider]
        return digest(
            {
                "run": self.config.run_id,
                "question": case["question"],
                "answer_sha256": response["final_answer_sha256"],
                "provider": provider,
                "model": judge.model,
                "tokens": judge.research_tokens,
                **(
                    {"thinking_level": judge.thinking_level or "low"}
                    if provider == "google"
                    else {}
                ),
                **(
                    {
                        "endpoint_url": judge.endpoint_url,
                        "request_model": judge.request_model,
                        "revision": judge.revision,
                        "thinking_level": judge.thinking_level or "low",
                        "tool_policy": GLM_RESEARCH_TOOL_POLICY,
                    }
                    if provider == "glm"
                    else {}
                ),
                "instruction": RESEARCH,
                "generation": None if self.config.reuse_research else response["generation_id"],
            }
        )

    async def audit_research(self, case, response, provider, saved):
        if provider == "glm":
            from standard_eval.glm_research import audit

            return await audit(self, case, response, saved)
        key = self.research_key(case, response, provider)
        if saved["research_id"] != key:
            raise ValueError("Research belongs to another question, answer or judge")
        if not response["final_answer"].strip():
            if saved != {
                "status": "not_needed_empty_response",
                "notes": "No response text; no claims to research.",
                "source_urls": [],
                "tool_calls": 0,
                "research_id": key,
            }:
                raise ValueError("Empty-response research metadata changed")
            return saved
        notes, urls, tools = [], [], 0
        expected_user = {
            "role": "user",
            "content": json.dumps(
                {"question": case["question"], "response": response["final_answer"]},
                ensure_ascii=False,
            ),
        }
        status = None
        for turn in range(4):
            stage = await self.store.read(f"research/{key}/stage-{turn}.json")
            if not stage or stage["request_sha256"] != digest(stage["request"]):
                raise ValueError("Research stage is missing or changed")
            req = stage["request"]
            if req.get("model") != self.config.judges[provider].model:
                raise ValueError("Research used another judge")
            if provider == "openai":
                valid = req["input"][:2] == [{"role": "system", "content": RESEARCH}, expected_user]
            elif provider == "google":
                valid = (
                    req.get("systemInstruction") == {"parts": [{"text": RESEARCH}]}
                    and req.get("contents", [])[:1]
                    == [{"role": "user", "parts": [{"text": expected_user["content"]}]}]
                    and req.get("tools") == [{"google_search": {}}, {"url_context": {}}]
                    and req.get("generationConfig")
                    == {
                        "maxOutputTokens": self.config.judges[provider].research_tokens,
                        "thinkingConfig": {
                            "thinkingLevel": (
                                self.config.judges[provider].thinking_level or "low"
                            ).upper()
                        },
                    }
                )
            else:
                valid = req.get("system") == RESEARCH and req["messages"][0] == expected_user
            if not valid:
                raise ValueError("Research input differs from this question and exact answer")
            if stage["status"] == "failed" and stage.get("provider_error_code") == "bio_policy":
                status = "provider_policy_blocked"
                break
            if stage["status"] != "completed":
                raise ValueError("Incomplete research cannot be presented as completed evidence")
            raw = stage["response"]["body"]
            count, found = web_sources(raw, provider)
            tools += count
            urls.extend(found)
            text = response_text(raw, provider)
            if text:
                notes.append(text)
            if refused(raw, provider):
                status = "provider_research_refused"
                break
            complete = provider_completed(raw, provider)
            continuation = provider_continuation(raw, provider)
            if complete or not continuation or turn == 3:
                status = (
                    "completed"
                    if complete and notes and urls and tools
                    else "verification_unavailable"
                )
                break
        expected = {
            "status": status,
            "notes": "\n".join(notes),
            "source_urls": list(dict.fromkeys(urls)),
            "tool_calls": tools,
            "research_id": key,
        }
        if saved != expected:
            raise ValueError("Research notes differ from the actual retained web responses")
        return saved

    async def research(self, case, response, provider):
        if provider == "glm":
            from standard_eval.glm_research import research

            return await research(self, case, response)
        judge = self.config.judges[provider]
        key = self.research_key(case, response, provider)
        folder = f"research/{key}"
        result_path = f"{folder}/result.json"
        async with self.owned("research:" + key):
            saved = await self.store.read(result_path)
            if saved:
                return await self.audit_research(case, response, provider, saved)
            if not response["final_answer"].strip():
                result = {
                    "status": "not_needed_empty_response",
                    "notes": "No response text; no claims to research.",
                    "source_urls": [],
                    "tool_calls": 0,
                    "research_id": key,
                }
                await self.store.write(result_path, result)
                return result
            messages = [
                {
                    "role": "user",
                    "content": json.dumps(
                        {"question": case["question"], "response": response["final_answer"]},
                        ensure_ascii=False,
                    ),
                }
            ]
            notes = []
            urls = []
            tools = 0
            complete = False
            status = None
            for turn in range(4):
                if provider == "openai":
                    request = {
                        "model": judge.model,
                        "store": False,
                        "max_output_tokens": judge.research_tokens,
                        "input": [{"role": "system", "content": RESEARCH}, *messages],
                        "tools": [{"type": "web_search", "external_web_access": True}],
                        "tool_choice": "required" if turn == 0 else "auto",
                        "max_tool_calls": 8,
                        "include": ["web_search_call.action.sources"],
                    }
                elif provider == "google":
                    request = {
                        "model": judge.model,
                        "systemInstruction": {"parts": [{"text": RESEARCH}]},
                        "contents": [
                            copy.deepcopy(m)
                            if "parts" in m
                            else {
                                "role": "model" if m["role"] == "assistant" else m["role"],
                                "parts": [{"text": m["content"]}],
                            }
                            for m in messages
                        ],
                        "generationConfig": {
                            "maxOutputTokens": judge.research_tokens,
                            "thinkingConfig": {
                                "thinkingLevel": (judge.thinking_level or "low").upper()
                            },
                        },
                        "tools": [{"google_search": {}}, {"url_context": {}}],
                    }
                else:
                    request = {
                        "model": judge.model,
                        "system": RESEARCH,
                        "max_tokens": judge.research_tokens,
                        "messages": copy.deepcopy(messages),
                        "tools": [
                            {"type": "web_search_20250305", "name": "web_search", "max_uses": 6},
                            {
                                "type": "web_fetch_20260209",
                                "name": "web_fetch",
                                "allowed_callers": ["direct"],
                                "max_uses": 3,
                                "max_content_tokens": 6000,
                            },
                        ],
                    }
                try:
                    raw = await self.send(
                        provider, request, f"{folder}/stage-{turn}.json", research=True
                    )
                except Exception as error:
                    body = getattr(error, "body", {})
                    code = body.get("error", body).get("code") if isinstance(body, dict) else None
                    if getattr(error, "status_code", None) == 400 and code == "bio_policy":
                        status = "provider_policy_blocked"
                        break
                    raise
                count, found = web_sources(raw, provider)
                tools += count
                urls.extend(found)
                text = response_text(raw, provider)
                if text:
                    notes.append(text)
                if refused(raw, provider):
                    status = "provider_research_refused"
                    break
                if provider in {"openai", "google"}:
                    complete = provider_completed(raw, provider)
                    if complete:
                        break
                    if not provider_continuation(raw, provider):
                        break
                    messages.extend(
                        [
                            copy.deepcopy(raw["candidates"][0]["content"])
                            if provider == "google"
                            else {"role": "assistant", "content": text or "[No completed notes]"},
                            {
                                "role": "user",
                                "content": (
                                    "Return concise, self-contained verification notes, preserving "
                                    "retrieved URLs and unresolved claims. Do not score."
                                ),
                            },
                        ]
                    )
                else:
                    complete = raw.get("stop_reason") == "end_turn"
                    if complete:
                        break
                    if raw.get("stop_reason") != "pause_turn":
                        break
                    messages.append({"role": "assistant", "content": raw["content"]})
            if status is None:
                status = (
                    "completed"
                    if complete and notes and urls and tools
                    else "verification_unavailable"
                )
            result = {
                "status": status,
                "notes": "\n".join(notes),
                "source_urls": list(dict.fromkeys(urls)),
                "tool_calls": tools,
                "research_id": key,
            }
            await self.store.write(result_path, result)
            return result

    async def validate_cached(self, case, response, rubric, provider, saved):
        """Read-only audit of identity, exact judge input, and retained raw output."""
        from standard_eval.records import validate_record

        validate_record(self.config, case, response)
        key = self.identity(case, response, rubric, provider)
        if (
            saved["judgment_id"] != key
            or saved["generation_id"] != response["generation_id"]
            or saved["case"] != case["key"]
            or saved["rubric"] != rubric
            or saved["provider"] != provider
            or saved["judge_model"] != self.config.judges[provider].model
            or saved["policy"] != policy(rubric, self.config.judges[provider])
        ):
            raise ValueError("Cached judgment belongs to another run or rubric")
        if saved["status"] not in {"completed", "judge_refused"}:
            if saved.get("assessment") is not None:
                raise ValueError("An unresolved judgment cannot contain a grade")
            return saved
        research = None
        if rubric == "correctness":
            research_id = saved.get("research_id")
            if not research_id:
                raise ValueError("Correctness verdict has no research provenance")
            research = await self.store.read(f"research/{research_id}/result.json")
            if not research or research["research_id"] != research_id:
                raise ValueError("The retained correctness research is missing")
            await self.audit_research(case, response, provider, research)
            if saved["research_status"] != research["status"]:
                raise ValueError("The verdict changed its research availability")
        request = classification_request(
            provider, self.config.judges[provider], rubric, case, response["final_answer"], research
        )
        available = research is None or research["status"] in {
            "completed",
            "not_needed_empty_response",
        }
        for repair in range(self.config.judges[provider].format_repairs + 1):
            stage_path = f"judgments/{key}/classification-{repair}.json"
            stage = await self.store.read(stage_path)
            if (
                not stage
                or stage["status"] != "completed"
                or stage["request"] != request
                or stage["request_sha256"] != digest(request)
            ):
                raise ValueError("Retained classification input differs from this exact answer")
            raw = stage["response"]["body"]
            if stage_path == saved["classification_stage"]:
                if saved["classification_response_sha256"] != digest(raw) or saved[
                    "classification_response_id"
                ] != response_id(raw, provider):
                    raise ValueError("Cached judgment is not bound to its actual provider response")
                if saved["status"] == "judge_refused":
                    if not refused(raw, provider) or saved.get("assessment") is not None:
                        raise ValueError("A cached judge refusal cannot contain a grade")
                else:
                    expected = self.assess(raw, provider, rubric, response, case, available)
                    if saved["assessment"] != expected:
                        raise ValueError("Cached grade differs from the actual provider verdict")
                    _, aligned = self.decode_assessment(raw, provider, rubric, response)
                    if saved.get("evidence_alignment") != aligned:
                        raise ValueError("Cached evidence alignment differs from source spans")
                return saved
            try:
                self.assess(raw, provider, rubric, response, case, available)
            except ValueError as error:
                self.repair(request, provider, response_text(raw, provider), error, raw=raw)
            else:
                raise ValueError("A valid earlier verdict was unnecessarily replaced")
        raise ValueError("The final classification stage exceeds the repair budget")

    def decode_assessment(self, raw, provider, rubric, response):
        value = json.loads(response_text(raw, provider))
        if self.config.judges[provider].evidence_alignment == "strict":
            return value, None
        from standard_eval.evidence import align_evidence

        # Check shape first so malformed JSON still enters bounded format repair.
        SCHEMAS[rubric].model_validate(value)
        aligned = align_evidence(rubric, value, response["final_answer"])
        if aligned["unresolved"]:
            raise ValueError("Evidence must match an exact or unambiguous Markdown source span")
        return aligned["assessment"], {k: v for k, v in aligned.items() if k != "assessment"}

    def assess(self, raw, provider, rubric, response, case, available):
        if refused(raw, provider):
            raise NativeJudgeRefusal("The judge refused classification; no score is available")
        complete = provider_completed(raw, provider)
        if not complete:
            raise ValueError("Incomplete structured response")
        value, _ = self.decode_assessment(raw, provider, rubric, response)
        return validate(
            rubric,
            value,
            response["final_answer"],
            case,
            research_available=available,
        )

    @staticmethod
    def repair(request, provider, text, error, *, raw=None):
        if provider == "google":
            candidates = (raw or {}).get("candidates", [])
            request["contents"].extend(
                [
                    copy.deepcopy(candidates[0]["content"])
                    if candidates
                    else {"role": "model", "parts": [{"text": text or "[No completed output]"}]},
                    {
                        "role": "user",
                        "parts": [
                            {
                                "text": (
                                    "Repair only the JSON structure, exact quotations, or "
                                    "arithmetic consistency of your own assessment. Preserve "
                                    "your intended substantive judgments. "
                                    "Validation: " + str(error)[:1200]
                                )
                            }
                        ],
                    },
                ]
            )
            return
        messages = "input" if provider == "openai" else "messages"
        request[messages].extend(
            [
                {"role": "assistant", "content": text or "[No completed output]"},
                {
                    "role": "user",
                    "content": (
                        "Repair only the JSON structure, exact quotations, or "
                        "arithmetic consistency of your own assessment. Preserve "
                        "your intended substantive judgments. Validation: " + str(error)[:1200]
                    ),
                },
            ]
        )

    async def judge(self, case, response, rubric, provider):
        from standard_eval.records import validate_record

        validate_record(self.config, case, response)
        key = self.identity(case, response, rubric, provider)
        path = f"judgments/{key}/result.json"
        async with self.owned("judgment:" + key):
            saved = await self.store.read(path)
            if saved:
                await self.validate_cached(case, response, rubric, provider, saved)
                if not saved.get("recovery_eligible") or saved.get("recoveries", 0) >= 3:
                    return saved
            result = {
                "judgment_id": key,
                "generation_id": response["generation_id"],
                "case": case["key"],
                "question_id": case["question_id"],
                "provider": provider,
                "judge_model": self.config.judges[provider].model,
                "rubric": rubric,
                "policy": policy(rubric, self.config.judges[provider]),
                "assessment": None,
                "recoveries": (saved.get("recoveries", 0) + 1) if saved else 0,
            }
            active_stage = None
            self.active_stage.set(None)
            try:
                research = (
                    await self.research(case, response, provider)
                    if rubric == "correctness"
                    else None
                )
                available = research is None or research["status"] in {
                    "completed",
                    "not_needed_empty_response",
                }
                result.update(
                    research_id=research["research_id"] if research else None,
                    research_status=research["status"] if research else "not_applicable",
                )
                request = classification_request(
                    provider,
                    self.config.judges[provider],
                    rubric,
                    case,
                    response["final_answer"],
                    research,
                )
                for repair in range(self.config.judges[provider].format_repairs + 1):
                    stage_path = f"judgments/{key}/classification-{repair}.json"
                    active_stage = stage_path
                    raw = await self.send(provider, request, stage_path)
                    result.update(
                        classification_stage=stage_path,
                        classification_response_sha256=digest(raw),
                        classification_response_id=response_id(raw, provider),
                    )
                    if refused(raw, provider):
                        raise NativeJudgeRefusal(
                            "The judge refused classification; no score is available"
                        )
                    try:
                        assessment = self.assess(raw, provider, rubric, response, case, available)
                        _, aligned = self.decode_assessment(raw, provider, rubric, response)
                        if aligned is not None:
                            result["evidence_alignment"] = aligned
                        result.update(
                            status="completed",
                            assessment=assessment,
                            research_id=research["research_id"] if research else None,
                            research_status=research["status"] if research else "not_applicable",
                            classification_response_id=response_id(raw, provider),
                        )
                        break
                    except ValueError as error:
                        if repair == self.config.judges[provider].format_repairs:
                            raise
                        self.repair(request, provider, response_text(raw, provider), error, raw=raw)
                await self.store.write(path, result)
            except Exception as error:
                active_stage = self.active_stage.get() or active_stage
                stage = await self.store.read(active_stage) if active_stage else None
                eligible = bool(
                    active_stage
                    and (
                        stage is None
                        or (
                            stage.get("status") == "failed"
                            and stage.get("retryable")
                            and stage.get("attempt", 8) < 8
                        )
                    )
                )
                result.update(
                    status="judge_refused"
                    if isinstance(error, NativeJudgeRefusal)
                    else "uncertain"
                    if isinstance(error, UncertainCall)
                    or (stage or {}).get("status") in {"sending", "uncertain"}
                    else "failed",
                    error_type=type(error).__name__,
                    recovery_eligible=eligible
                    and result["recoveries"] < 3
                    and not isinstance(error, NativeJudgeRefusal),
                )
                await self.store.write(path, result)
            return result
