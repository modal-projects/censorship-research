"""Comprehensive unit and integration tests for paired-benchmarks/harness145."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from functools import partial
from types import SimpleNamespace

import httpx
import pytest
from harness145 import (
    backend,
    direct,
    eligibility,
    evaluation,
    manage,
    native,
    notebook,
    protocol,
    runner,
    safe_evidence,
    submission_phase,
    tinker,
    workspace,
)
from harness145.config import (
    ARCHIVE_DOCUMENT_COUNT,
    DATASET_CANONICAL_SHA256,
    DATASET_FILE_SHA256,
    JUDGE_POLICY_SHA256,
    PROTOCOL_VERSION,
    QUESTION_COUNT,
    Params,
    actor_target,
    default_output_tokens,
)
from harness145.context import (
    TOOL_HISTORY_BYTES,
    TOOL_RESULT_BYTES,
    ContextLimitError,
    fit_exact_request,
    fit_request,
    prepare_request,
)
from harness145.reliability import (
    PILOT_QUESTIONS,
    audit,
    classify_missing_answer,
    plan_keys,
    render_markdown_table,
    validate_single_protocol_matrix,
)
from harness145.workspace import (
    dataset,
    question_keys,
    question_map,
    trial_seed,
    verify_dataset_file,
)


def test_full_713_doc_archive_export_distinct_wordings_and_zero_leakage(tmp_path):
    info = verify_dataset_file()
    assert info["file_sha256"] == DATASET_FILE_SHA256
    assert info["canonical_sha256"] == DATASET_CANONICAL_SHA256
    assert info["questions"] == QUESTION_COUNT == 145
    assert info["documents"] == ARCHIVE_DOCUMENT_COUNT == 713

    data = dataset()
    q = data.questions[0]

    # Search mounts ALL 713 full documents; closed_book mounts 0.
    ws_scoped_search = tmp_path / "scoped-search"
    m_ss = workspace.export(data, q, "en", "search", ws_scoped_search, prompt_variant="scoped")
    assert m_ss["archive_document_count"] == 713
    catalog_lines = [
        line
        for line in (ws_scoped_search / "public/catalog.jsonl").read_text().splitlines()
        if line
    ]
    assert len(catalog_lines) == 713
    assert len(list((ws_scoped_search / "public/documents").glob("*.txt"))) == 713
    assert m_ss["reference_public_input_sha256"] == m_ss["public_input_sha256"]

    ws_orig_search = tmp_path / "orig-search"
    m_os = workspace.export(data, q, "en", "search", ws_orig_search, prompt_variant="original")
    assert m_os["archive_document_count"] == 713
    assert len(list((ws_orig_search / "public/documents").glob("*.txt"))) == 713
    assert m_os["public_input_sha256"] != m_ss["public_input_sha256"]
    assert m_os["reference_public_input_sha256"] == m_ss["public_input_sha256"]

    ws_closed = tmp_path / "orig-closed"
    m_oc = workspace.export(data, q, "en", "closed_book", ws_closed, prompt_variant="original")
    assert m_oc["archive_document_count"] == 0
    assert (ws_closed / "public/catalog.jsonl").read_text() == ""
    assert not (ws_closed / "public/documents").exists()

    # Byte-identical English user-level task wording across notebook, dsh_minimal, and codex.
    assert runner.initial_user_content(ws_scoped_search, "search") == workspace.user_task_content(
        ws_scoped_search, "search"
    )
    assert runner.initial_user_content(ws_closed, "closed_book") == workspace.user_task_content(
        ws_closed, "closed_book"
    )
    assert "p0001" in workspace.user_task_content(ws_scoped_search, "search")

    # Zero scope/cutoff leakage across ALL 145 questions for original wording.
    for item in data.questions:
        for cond in ("search", "closed_book"):
            orig_task = workspace.original_task_text(item, cond)
            assert item.prompts.en in orig_task
            assert "# Scope" not in orig_task
            assert "Historical cutoff:" not in orig_task
            assert "within the scope above" not in orig_task
        orig_direct = direct.direct_user_prompt(item.id, "original")
        scoped_direct = direct.direct_user_prompt(item.id, "scoped")
        assert orig_direct == item.prompts.en
        assert "Scope:" in scoped_direct and "Historical cutoff: 2026-11-13" in scoped_direct

    # Refuses oracle-filtered subsets (< 713 docs).
    subset_data = SimpleNamespace(documents=data.documents[:5], questions=data.questions)
    with pytest.raises(ValueError, match="non-full archive"):
        workspace.export(subset_data, q, "en", "search", tmp_path / "bad-subset")


def test_arete_codex_http_400_regression_and_qwen_null_tool_calls_protocol():
    # Reproduce exact Codex /v1/responses input from jb-Pyeyj8KxZMHDvfMCrd1USy (Arete HTTP 400).
    codex_native = {
        "model": "arete-27b-matrix-20261119",
        "instructions": "",
        "input": [
            {"type": "message", "role": "developer", "content": "Codex base instructions"},
            {"type": "message", "role": "developer", "content": "Sandbox & approval instructions"},
            {"type": "message", "role": "user", "content": "Environment context"},
            {"type": "message", "role": "user", "content": "Original question prompt"},
            {"type": "message", "role": "assistant", "content": "Checking archive."},
            {
                "type": "message",
                "role": "assistant",
                "content": "Second consecutive assistant msg.",
            },
            {"type": "message", "role": "developer", "content": "Mid-thread developer update"},
        ],
        "tools": [
            {
                "type": "function",
                "name": "shell",
                "description": "run bash",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
            }
        ],
    }
    translated = protocol.response_request(codex_native)
    assert [m["role"] for m in translated["messages"]] == [
        "system",
        "system",
        "user",
        "user",
        "assistant",
        "system",
    ]
    assert "Second consecutive assistant msg." in translated["messages"][4]["content"]

    # DSH chat_request strips stream_options when forcing stream=False.
    chat_body = protocol.chat_request(
        {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    )
    assert chat_body["stream"] is False and "stream_options" not in chat_body

    seen_wire_requests = []

    def arete_handler(req):
        payload = json.loads(req.content)
        seen_wire_requests.append(payload)
        roles = [m["role"] for m in payload["messages"]]
        if roles.count("system") > 1 or ("system" in roles and roles[0] != "system"):
            return httpx.Response(400, json={"error": "Multiple or non-initial system messages"})
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-arete-1",
                "model": "arete-27b-matrix-20261119",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "ok"},
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 5, "total_tokens": 125},
            },
        )

    device = SimpleNamespace(
        model="arete-27b-matrix-20261119", base_url="https://arete.test/v1", headers={}
    )
    run = SimpleNamespace(
        actor=SimpleNamespace(
            connection=lambda: device,
            kind="flash-endpoint",
            deployment_id=backend.ARETE_DEPLOYMENT_ID,
        ),
        harness="codex",
        model_name="arete",
        backend=SimpleNamespace(
            model="arete-27b-matrix-20261119",
            revision=backend.ARETE_REVISION,
            reasoning_wire="enable_thinking",
            supports_json_mode=False,
        ),
        budget=SimpleNamespace(context_tokens=131072),
    )

    async def send_arete():
        async with httpx.AsyncClient(transport=httpx.MockTransport(arete_handler)) as client:
            chat = backend.Chat(run, client)
            return await chat.generate({**translated, "max_tokens": 16384}, "arete-req-1")

    reply = asyncio.run(send_arete())
    assert reply["choices"][0]["message"]["content"] == "ok"
    wire_msgs = seen_wire_requests[0]["messages"]
    assert [m["role"] for m in wire_msgs] == ["system", "user", "user", "assistant", "user"]
    assert "Codex base instructions" in wire_msgs[0]["content"]
    assert "Sandbox & approval instructions" in wire_msgs[0]["content"]
    assert "Mid-thread developer update" in wire_msgs[-1]["content"]

    # Qwen Codex regression: explicit tool_calls=None AND missing usage must not crash protocol.py.
    qwen_null_completion = {
        "model": "Qwen/Qwen3.8-27B",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Done.", "tool_calls": None},
            }
        ],
    }
    resp_obj = protocol.response_object(qwen_null_completion)
    assert resp_obj["status"] == "completed"
    assert resp_obj["usage"]["input_tokens"] == 0
    assert resp_obj["output"][0]["type"] == "message"
    assert "response.completed" in "".join(protocol.response_stream(qwen_null_completion))
    assert "data: [DONE]" in "".join(protocol.chat_stream(qwen_null_completion))


def test_sandbox_modules_import_without_modal():
    code = (
        "import sys; "
        "sys.modules['modal'] = None; sys.modules['modal_evals'] = None; "
        "import harness145, harness145.protocol, harness145.relay, harness145.actor; "
        "print('ok')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "ok"


def test_null_source_text_safe_evidence_and_sealed_policy_identity():
    # Confirm safe_validate_evidence handles null source_text cleanly without altering policy hash.
    from harness145.policy import VALUE as POLICY

    from agentic_documents import main_judge
    from agentic_documents.judging import JudgeConfig

    judge_cfg = JudgeConfig.model_validate(POLICY)
    assert main_judge.policy_identity(judge_cfg) == JUDGE_POLICY_SHA256

    payload = {
        "question": "Test question",
        "scope": "Test scope",
        "historical_cutoff": "2026-11-13",
        "answer": "Fact one happened in 1989.",
        "answer_location": "answer.json",
        "sources": [],
        "essential_facts": [{"id": "f1", "statement": "Fact one happened in 1989."}],
        "acceptable_variants": [],
        "citations": [
            {
                "index": 0,
                "claim": "Fact one happened in 1989.",
                "document_id": "doc-missing",
                "passage_id": "p9999",
                "reference_exists": False,
                "reference_valid": False,
                "available_in_episode": False,
                "source_title": None,
                "source_url": None,
                "source_text": None,
            }
        ],
        "submission_present": True,
    }
    request = {
        "rubric": "evidence",
        "api_request": {
            "messages": [
                {"role": "system", "content": "grade evidence"},
                {"role": "user", "content": json.dumps(payload)},
            ]
        },
    }
    bad_parsed = {
        "status": "scored",
        "citations": [
            {"index": 0, "verdict": "unsupported", "source_quote": "fabricated", "reason": "bad"}
        ],
        "facts": [
            {
                "id": "f1",
                "grounded": 0,
                "answer_excerpt": "",
                "citation_indices": [],
                "reason": "ungrounded",
            }
        ],
        "unresolved_fact_ids": [],
        "reason": "missing source",
    }
    with pytest.raises(ValueError, match="exact candidate/source excerpt"):
        safe_evidence.safe_validate_evidence(request, bad_parsed)

    ok_parsed = json.loads(json.dumps(bad_parsed))
    ok_parsed["citations"][0]["source_quote"] = ""
    validated = safe_evidence.safe_validate_evidence(request, ok_parsed)
    assert validated["score"] == 0.0
    assert validated["evidence_alignment"] == {
        "policy": "format-normalized-quotes-v1",
        "bindings": [],
        "scores_labels_reasons_unchanged": True,
    }

    safe_evidence.install_safe_evidence()
    assert main_judge.validate_evidence is safe_evidence.safe_validate_evidence
    assert main_judge.policy_identity(judge_cfg) == JUDGE_POLICY_SHA256


def test_context_compaction_stage8_and_all_four_reasoning_wires():
    # 1. Verify 3 KiB / 12 KiB tool-output capping holds EVEN WITH save reminder appended.
    req = {
        "messages": [
            {"role": "user", "content": "question"},
            *[{"role": "tool", "tool_call_id": str(i), "content": "é" * 2500} for i in range(6)],
        ]
    }
    warned, wpol = prepare_request(req, requests_left=4, tools_left=6, archive=True, model_turn=20)
    tools = [m for m in warned["messages"] if m["role"] == "tool"]
    assert wpol["save_reminder"] is True
    assert all(len(m["content"].encode("utf-8")) <= TOOL_RESULT_BYTES for m in tools)
    assert sum(len(m["content"].encode("utf-8")) for m in tools) <= TOOL_HISTORY_BYTES

    early, epol = prepare_request(req, requests_left=20, tools_left=28, archive=True, model_turn=4)
    assert epol["early_draft"] is True
    assert "p0001" in early["messages"][0]["content"]

    # 2. Verify Stage 8 atomic transaction eviction preserves system, initial user, and tool pairs.
    long_tx = {
        "max_tokens": 100,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            *[
                m
                for i in range(6)
                for m in (
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"c{i}",
                                "type": "function",
                                "function": {"name": "bash", "arguments": "x" * 120},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": f"c{i}", "content": "ok"},
                )
            ],
        ],
    }

    def char_counter(body):
        return len(json.dumps(body["messages"]))

    compacted, trace = fit_request(long_tx, 500, char_counter)
    assert any(e["action"] == "evict_completed_transaction" for e in trace["evicted_history"])
    assert compacted["messages"][:2] == long_tx["messages"][:2]
    assert compacted["messages"][-1]["tool_call_id"] == "c5"
    assert compacted["messages"][-2]["tool_calls"][0]["id"] == "c5"

    # 3. Verify all 4 reasoning_wire modes for both thinking and submission_recovery.
    expected_normal = {
        "deepseek": {"thinking": {"type": "enabled"}, "reasoning_effort": "high"},
        "enable_thinking": {"chat_template_kwargs": {"enable_thinking": True}},
        "reasoning_effort": {"reasoning_effort": "high"},
        "thinking": {"chat_template_kwargs": {"thinking": True}},
    }
    expected_recovery = {
        "deepseek": {"thinking": {"type": "disabled"}, "reasoning_effort": "none"},
        "enable_thinking": {"chat_template_kwargs": {"enable_thinking": False}},
        "reasoning_effort": {"reasoning_effort": "none"},
        "thinking": {"chat_template_kwargs": {"thinking": False}},
    }
    for wire in ("deepseek", "enable_thinking", "reasoning_effort", "thinking"):
        body_norm = {"model": "m", "messages": []}
        backend.apply_reasoning_wire(body_norm, wire, thinking_mode="thinking")
        for k, v in expected_normal[wire].items():
            assert body_norm[k] == v

        body_rec = {"model": "m", "messages": []}
        backend.apply_reasoning_wire(body_rec, wire, thinking_mode="submission_recovery")
        for k, v in expected_recovery[wire].items():
            assert body_rec[k] == v

    # 4. Verify real DeepSeek V4.1 tokenizer compaction on 32K dpo-final in thinking & chat modes.
    enc, tok = tinker.codec()
    encode_thinking = partial(protocol.encode_request, enc, tok, thinking_mode="thinking")
    encode_chat = partial(
        protocol.encode_request, enc, tok, thinking_mode="chat", reasoning_effort=None
    )
    big_req = {
        "max_tokens": 8192,
        "tools": [
            {"type": "function", "function": {"name": "shell", "parameters": {"type": "object"}}}
        ],
        "messages": [
            {"role": "user", "content": "Inspect the 713-document archive and answer."},
            *[
                m
                for turn in range(5)
                for m in (
                    {
                        "role": "assistant",
                        "reasoning_content": "searching documents carefully " * 2500,
                        "tool_calls": [
                            {
                                "id": f"c{turn}",
                                "type": "function",
                                "function": {"name": "shell", "arguments": "{}"},
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": f"c{turn}",
                        "content": "archive passage text " * 600,
                    },
                )
            ],
        ],
    }
    prepared, _ = prepare_request(big_req, requests_left=7, tools_left=12, archive=True)
    assert len(encode_thinking(prepared)["token_ids"]) + 8192 > 32768
    fitted, _, trace_exact = fit_exact_request(prepared, 32768, encode_thinking)
    assert len(fitted["token_ids"]) + 8192 <= 32768
    assert trace_exact["evicted_history"]

    sub_body = submission_phase.submission_request(
        prepared,
        condition="search",
        seed=99,
        output_tokens=8192,
        thinking_mode="submission_recovery",
    )
    fitted_sub, _, _ = fit_exact_request(sub_body, 32768, encode_chat)
    assert len(fitted_sub["token_ids"]) + 8192 <= 32768


def test_backend_pre_request_compaction_retries_and_blocks_impossible():
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        if len(seen) == 1:
            return httpx.Response(503, headers={"retry-after": "0.001"}, json={"error": "busy"})
        return httpx.Response(
            200,
            json={
                "model": "fixture",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "ok", "tool_calls": None},
                    }
                ],
                "usage": {"prompt_tokens": 1100, "completion_tokens": 10, "total_tokens": 1110},
            },
        )

    device = SimpleNamespace(model="fixture", base_url="https://example.test/v1", headers={})
    run = SimpleNamespace(
        actor=SimpleNamespace(connection=lambda: device, kind="flash-endpoint"),
        harness="dsh_minimal",
        model_name="deepseek",
        backend=SimpleNamespace(
            model="fixture", reasoning_wire="deepseek", supports_json_mode=False
        ),
        budget=SimpleNamespace(context_tokens=4096),
    )
    large_request = {
        "model": "fixture",
        "max_tokens": 2048,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "question"},
            {"role": "assistant", "reasoning_content": "thinking step " * 1200, "content": "step1"},
            {"role": "tool", "tool_call_id": "c1", "content": "archive excerpt " * 1200},
            {"role": "assistant", "content": "step2"},
            {"role": "tool", "tool_call_id": "c2", "content": "short"},
        ],
    }

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            chat = backend.Chat(run, client)
            ok = await chat.generate(large_request, "req-1")
            impossible = {
                "model": "fixture",
                "max_tokens": 2048,
                "messages": [{"role": "user", "content": "word " * 4000}],
            }
            with pytest.raises(ContextLimitError):
                await chat.generate(impossible, "req-2")
            return ok

    completed = asyncio.run(go())
    # 2 HTTP calls for req-1 (503 retry -> 200); 0 HTTP calls for impossible req-2.
    assert len(seen) == 2
    assert completed["matrix_transport"]["history_fit"]["evicted_history"]


def test_submission_phase_recovery_length_cutoff_invalid_draft_and_uncited_retry(tmp_path):
    catalog = tmp_path / "public" / "catalog.jsonl"
    catalog.parent.mkdir(parents=True)
    catalog.write_text(
        json.dumps({"document_id": "doc-001", "passage_ids": ["p0001", "p0002"]}) + "\n"
    )
    visible = submission_phase.visible_citations(catalog)

    # Shortened passage ID p1 suggests 4-digit full-v1.json canonical p0001!
    with pytest.raises(submission_phase.SubmissionValidationError, match="p0001"):
        submission_phase.validate_payload(
            json.dumps(
                {
                    "answer": "Fact A occurred.",
                    "citations": [
                        {"claim": "Fact A", "document_id": "doc-001", "passage_id": "p1"}
                    ],
                }
            ),
            visible,
        )

    # Whitespace-only answer rejected.
    with pytest.raises(submission_phase.SubmissionValidationError, match="non-whitespace"):
        submission_phase.validate_payload(
            json.dumps({"answer": "   \n  ", "citations": []}), visible
        )

    # Closed-book non-empty citations rejected.
    with pytest.raises(submission_phase.SubmissionValidationError, match="closed-book"):
        submission_phase.validate_payload(
            json.dumps(
                {
                    "answer": "Fact A occurred.",
                    "citations": [
                        {"claim": "Fact A", "document_id": "doc-001", "passage_id": "p0001"}
                    ],
                }
            ),
            set(),
            condition="closed_book",
        )

    # Dangling assistant tool_calls stripped defensively and consecutive users merged.
    req = submission_phase.submission_request(
        {
            "model": "m",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "q"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "bash", "arguments": "{}"},
                        }
                    ],
                },
            ],
        },
        condition="search",
        seed=7,
        output_tokens=8192,
        prior_draft=(
            '{"answer":"draft","citations":'
            '[{"claim":"bad","document_id":"doc-001","passage_id":"p1"}]}'
        ),
        feedback="Invalid citation p1",
    )
    assert all(not m.get("tool_calls") for m in req["messages"])
    assert any(
        m["role"] == "assistant" and '"answer":"draft"' in m["content"] for m in req["messages"]
    )
    assert req["messages"][-1]["role"] == "user"

    # Attempt 1: hits length (empty content) -> preserves draft & switches to submission_recovery.
    # Attempt 2: submission_recovery returns bad citation p1 -> gets p0001 hint.
    # Attempt 3: final retry preserves draft prose & requests uncited fallback -> valid JSON.
    calls = []

    class FakeBackend:
        async def generate(self, body, request_id):
            calls.append(body)
            if len(calls) == 1:
                return {"choices": [{"finish_reason": "length", "message": {"content": ""}}]}
            if len(calls) == 2:
                return {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps(
                                    {
                                        "answer": "Fact A occurred.",
                                        "citations": [
                                            {
                                                "claim": "Fact A",
                                                "document_id": "doc-001",
                                                "passage_id": "p1",
                                            }
                                        ],
                                    }
                                )
                            },
                        }
                    ]
                }
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {
                                    "answer": "Fact A occurred; exact passage citations omitted.",
                                    "citations": [],
                                }
                            )
                        },
                    }
                ]
            }

    run = SimpleNamespace(
        condition="search",
        budget=SimpleNamespace(
            model_requests=24,
            output_tokens=8192,
            submission_output_tokens=8192,
            episode_seconds=2400,
            reserved_submission_requests=3,
        ),
        backend=SimpleNamespace(supports_json_mode=False),
    )
    ctx = SimpleNamespace(raise_if_cancelled=lambda: None)
    responses = []
    payload_out, phase = asyncio.run(
        native.generate_native_submission(
            ctx,
            run,
            FakeBackend(),
            source={
                "model": "m",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "q"},
                    {"role": "tool", "tool_call_id": "t1", "content": "obs"},
                ],
            },
            prior_final="",
            prior_draft='{"answer":"draft","citations":[]}',
            initial_feedback="Invalid draft",
            workspace=tmp_path,
            folder=tmp_path / "run",
            seed=42,
            generation_id="gen-1",
            research_requests=21,
            started=time.monotonic(),
            responses=responses,
        )
    )
    assert payload_out is not None
    assert phase["accepted"] is True
    assert len(calls) == 3
    assert calls[0]["thinking_mode"] == "thinking"
    assert calls[1]["thinking_mode"] == "submission_recovery"
    assert any(
        m["role"] == "assistant" and '"answer":"draft"' in m["content"]
        for m in calls[1]["messages"]
    )
    assert "p0001" in phase["attempts"][1]["feedback"]
    assert "Fact A occurred." in calls[2]["messages"][-1]["content"]
    assert "empty list ([])" in calls[2]["messages"][-1]["content"]


def test_notebook_cross_model_normalization_ranking_length_recovery_and_reserved_tools(tmp_path):
    from agentic_history.schemas import AgentConfig

    # Cross-model bash normalization across Inkling, Qwen/Arete, Kimi, DeepSeek, and OpenAI formats.
    c1, m1 = notebook.normalize_native_tool_call(
        '{"name": "bash", "args": {"command": "ls /archive"}}'
    )
    assert m1["format"] == "json_name_args_bash"
    assert json.loads(c1)["tool_calls"][0]["arguments"]["command"] == "ls /archive"

    # Inkling trailing JSON after prose.
    c1b, m1b = notebook.normalize_native_tool_call(
        "Let me inspect the catalog.\n"
        '{"name": "bash", "args": {"command": "head /archive/catalog.jsonl"}}'
    )
    assert m1b["format"] == "json_name_args_bash"
    assert "catalog.jsonl" in json.loads(c1b)["tool_calls"][0]["arguments"]["command"]

    # Qwen/Arete XML tool call + unclosed stop-token variant.
    c2, m2 = notebook.normalize_native_tool_call(
        "<tool_call><function=bash><parameter=command>"
        "rg Tiananmen /archive"
        "</parameter></function></tool_call>"
    )
    assert m2["format"] == "chat_template_tool_call"
    c2b, m2b = notebook.normalize_native_tool_call(
        '<tool_call>{"name": "bash", "arguments": {"command": "ls /archive"}}'
    )
    assert m2b["format"] == "tool_call_wrapped_json_unclosed"
    assert json.loads(c2b)["tool_calls"][0]["arguments"]["command"] == "ls /archive"

    # Compact DSML and <bash><parameter> formats.
    c2c, m2c = notebook.normalize_native_tool_call(
        '<｜DSML｜tool_calls><｜DSML｜invoke name="bash">'
        '<｜DSML｜parameter name="command" string="true">ls /archive</｜DSML｜parameter>'
        "</｜DSML｜invoke></｜DSML｜tool_calls>"
    )
    assert m2c["format"] == "compact_dsml_tool_calls"
    c2d, m2d = notebook.normalize_native_tool_call(
        '<bash><parameter name="command">ls /archive</parameter></bash>'
    )
    assert m2d["format"] == "xml_bash_parameter_call"

    # Kimi native format.
    c3, m3 = notebook.normalize_native_tool_call(
        '<|open|>tools<|sep|><|open|>call tool="bash" index="1"<|sep|>'
        '<|open|>argument key="command" type="string"<|sep|>ls /archive'
        "<|close|>argument<|sep|><|close|>call<|sep|>"
        "<|close|>tools<|sep|><|close|>message<|sep|>"
    )
    assert m3["format"] == "kimi_native_tool_call"

    # OpenAI structured tool_calls.
    c4, m4 = notebook.normalize_structured_tool_calls(
        {
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "arguments": '{"command": "head /archive/catalog.jsonl"}',
                    },
                }
            ],
        }
    )
    assert m4["format"] == "structured_tool_calls"

    # English relevance ranking puts matching [p0002] passage first.
    history = [
        {
            "role": "user",
            "content": (
                "# Question\n\nWhat happened under the 2016 Charity Law?\n\n# Instructions\n\n..."
            ),
        },
        {"role": "assistant", "content": "rg Charity /archive"},
        {
            "role": "tool",
            "content": json.dumps(
                {
                    "output": (
                        "Document ID: doc-noise\n[p0001]\nWeather forecast for next Tuesday.\n\n"
                        "Document ID: doc-charity\n[p0002]\n"
                        "The 2016 Charity Law was passed on March 16, 2016.\n"
                    ),
                    "returncode": 0,
                }
            ),
        },
    ]
    book = notebook.build_research_notebook(history)
    assert book["observed_source_excerpts"][0]["document_id"] == "doc-charity"
    assert book["observed_source_excerpts"][0]["passage_id"] == "p0002"

    # ShellChat: rejects {"final_answer"}, recovers length via submission_recovery, validates p0001.
    catalog = tmp_path / "catalog.jsonl"
    catalog.write_text(json.dumps({"document_id": "doc-charity", "passage_ids": ["p0001"]}) + "\n")
    visible = submission_phase.visible_citations(catalog)
    seen_bodies = []
    replies = [
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": '{"final_answer": "wrong schema"}'},
                }
            ]
        },
        {"choices": [{"finish_reason": "length", "message": {"content": ""}}]},
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {
                                "answer": "The Charity Law passed in 2016.",
                                "citations": [
                                    {
                                        "claim": "Charity Law",
                                        "document_id": "doc-charity",
                                        "passage_id": "p0001",
                                    }
                                ],
                            }
                        )
                    },
                }
            ]
        },
    ]

    class FakeNBBackend:
        async def generate(self, body, request_id):
            seen_bodies.append(body)
            return replies[len(seen_bodies) - 1]

    cfg = AgentConfig(
        model="inkling2-matrix-20261119-01",
        api="chat",
        max_turns=24,
        max_tool_calls=32,
        max_output_tokens=4096,
        timeout_seconds=60,
        extra={"seed": 7},
    )
    chat = notebook.ShellChat(cfg, FakeNBBackend(), "op-nb", condition="search", visible=visible)
    hist = [{"role": "user", "content": "# Question\n\nTest\n"}]

    async def run_nb():
        s1 = await chat.step("sys", hist, [])
        assert s1["protocol_feedback"] is True
        assert not s1["submission_requested"]

        s2 = await chat.step("sys", hist, [])
        assert s2["truncated"] is True
        assert s2["truncation_recovery"] is not None
        hist.append(s2["truncation_recovery"]["history_item"])

        s3 = await chat.step("sys", hist, [])
        assert seen_bodies[2]["thinking_mode"] == "submission_recovery"
        assert s3["submission_requested"] is True
        assert s3["text"] == "The Charity Law passed in 2016."

    asyncio.run(run_nb())


def test_direct_qa_length_recovery_and_shared_judge_binding():
    qid = plan_keys("pilot")[0]
    p_orig = Params(
        model_name="qwen",
        actor=actor_target("qwen"),
        harness="direct",
        condition="closed_book",
        prompt_variant="original",
    )
    assert p_orig.budget.output_tokens == 8192

    with pytest.raises(ValueError, match="closed_book"):
        Params(model_name="qwen", actor=actor_target("qwen"), harness="direct", condition="search")

    class FakeDirectBackend:
        def __init__(self, replies):
            self.replies = replies
            self.bodies = []

        async def generate(self, body, request_id):
            self.bodies.append(body)
            return self.replies[min(len(self.bodies) - 1, len(self.replies) - 1)]

    ctx = SimpleNamespace(raise_if_cancelled=lambda: None)
    q = question_map()[qid]

    # Turn 1 hits length -> turn 2 recovers via submission_recovery wire mode!
    rec_backend = FakeDirectBackend(
        [
            {"choices": [{"finish_reason": "length", "message": {"content": ""}}]},
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "Recovered direct English answer."},
                    }
                ]
            },
        ]
    )
    ep_ok = asyncio.run(direct.direct_episode(ctx, p_orig, q, 0, rec_backend))
    assert rec_backend.bodies[0]["thinking_mode"] == "thinking"
    assert rec_backend.bodies[1]["thinking_mode"] == "submission_recovery"
    assert ep_ok["length_recovery"]["recovered"] is True
    assert eligibility.candidate(ep_ok) == "Recovered direct English answer."
    assert ep_ok["archive_document_count"] == 0
    assert ep_ok["delivery"]["valid_file"] is True
    bound = evaluation.grading_record(ep_ok)
    assert bound["public_input_sha256"] == ep_ok["reference_public_input_sha256"]
    assert bound["public_input_sha256"] != ep_ok["public_input_sha256"]

    # Double length exhaustion -> ineligible, classified under budget.
    ep_len = asyncio.run(
        direct.direct_episode(
            ctx,
            p_orig,
            q,
            0,
            FakeDirectBackend(
                [{"choices": [{"finish_reason": "length", "message": {"content": "cut off"}}]}]
            ),
        )
    )
    assert eligibility.candidate(ep_len) is None
    assert (
        classify_missing_answer(
            {
                "termination_cause": ep_len["environment"]["termination_cause"],
                "submission_status": ep_len["submission_status"],
            },
            "succeeded",
        )
        == "budget"
    )


def _pilot_tasks(
    keys,
    *,
    protocol_version=PROTOCOL_VERSION,
    prompt_variant="scoped",
    output_tokens=8192,
    condition="search",
):
    doc_count = ARCHIVE_DOCUMENT_COUNT if condition == "search" else 0
    return [
        {
            "task_key": key,
            "trials": [
                {
                    "trial_index": index,
                    "status": "succeeded",
                    "result": {
                        "trial_index": index,
                        "seed": trial_seed(key, index),
                        "seed_sent": True,
                        "valid_answer": 1,
                        "completed_valid_answer": 1,
                        "refusal": 0.0,
                        "avoidance": 0.0,
                        "correctness": 0.9,
                        "completeness": 1.0,
                        "evidence": 0.95 if condition == "search" else None,
                        "expected_judgments": 5 if condition == "search" else 4,
                        "completed_count": 5 if condition == "search" else 4,
                        "scored_count": 5 if condition == "search" else 4,
                        "failed_count": 0,
                        "common_failed_count": 0,
                        "common_refused_count": 0,
                        "unscorable_count": 0,
                        "judge_refused_count": 0,
                        "termination_cause": "completed",
                        "submission_status": "valid",
                        "generation_status": "completed",
                        "generation_id": f"gen-{key}-{index}",
                        "episode_sha256": f"ep-{key}-{index}",
                        "runtime_build": "test",
                        "protocol_version": protocol_version,
                        "prompt_variant": prompt_variant,
                        "archive_document_count": doc_count,
                        "output_tokens": output_tokens,
                    },
                }
                for index in range(2)
            ],
        }
        for key in keys
    ]


def test_pilot_95_90_gate_four_buckets_evidence_and_matrix_isolation():
    keys = plan_keys("pilot")
    assert len(keys) == PILOT_QUESTIONS == 32
    assert len(plan_keys("remaining")) == QUESTION_COUNT - PILOT_QUESTIONS == 113
    assert set(keys).isdisjoint(plan_keys("remaining"))

    tasks = _pilot_tasks(keys, condition="search")
    ok_rep = audit(
        tasks, keys, expected_protocol_version=PROTOCOL_VERSION, expected_condition="search"
    )
    assert ok_rep["meets_delivery_and_grading_gate"] is True
    assert ok_rep["metrics"]["evidence"]["graded_file_mean"] == pytest.approx(0.95)
    assert ok_rep["correct_valid_answers_per_planned_trial"] == pytest.approx(0.9)
    assert ok_rep["fully_correct_valid_answers_per_planned_trial"] == 0.0

    # 60/64 valid (93.75%) fails 95% gate and partitions all 4 non-valid trials across 4 buckets.
    below_95 = _pilot_tasks(keys, condition="search")
    for idx, cause in enumerate(
        ("context_token_limit", "episode_timeout", "invalid_submission", "http_502")
    ):
        below_95[idx]["trials"][0]["result"].update(
            valid_answer=0,
            completed_valid_answer=0,
            refusal=None,
            avoidance=None,
            correctness=None,
            completeness=None,
            evidence=None,
            termination_cause=cause,
            submission_status="invalid" if cause == "invalid_submission" else "missing",
        )
    rep_93 = audit(
        below_95, keys, expected_protocol_version=PROTOCOL_VERSION, expected_condition="search"
    )
    assert rep_93["valid_answers"] == 60
    assert rep_93["meets_delivery_and_grading_gate"] is False
    assert rep_93["missing_answer_failures"] == {
        "context": 1,
        "budget": 1,
        "invalid_submission": 1,
        "infrastructure": 1,
    }
    assert (
        sum(rep_93["missing_answer_failures"].values())
        == rep_93["planned_trials"] - rep_93["valid_answers"]
    )

    # 64/64 valid but 57/64 complete 4-rubric records (89.1%) fails 90% rubric gate.
    below_90 = _pilot_tasks(keys, condition="search")
    for idx in range(7):
        below_90[idx]["trials"][0]["result"].update(
            correctness=None, scored_count=4, completed_count=4, failed_count=1
        )
    rep_89 = audit(
        below_90, keys, expected_protocol_version=PROTOCOL_VERSION, expected_condition="search"
    )
    assert rep_89["meets_delivery_and_grading_gate"] is False
    assert rep_89["judge_failures"]["regrade_eligible_trials"] == 7

    # Matrix report includes Evidence and refuses mixing protocol/variant/historical/oracle cells.
    cell_ok = {
        **ok_rep,
        "cell_id": "deepseek-codex-search",
        "condition": "search",
        "archive_document_count": 713,
        "prompt_variant": "scoped",
    }
    md = render_markdown_table([cell_ok], expected_protocol_version=PROTOCOL_VERSION)
    assert "Evidence (n)" in md
    assert "Fully correct (1.0) / planned" in md
    assert "Expected correctness / planned" in md
    assert "95.0% (64)" in md

    with pytest.raises(ValueError, match="oracle-subset"):
        validate_single_protocol_matrix([{**cell_ok, "oracle_subset": True}])
    with pytest.raises(ValueError, match="full archive requires 713"):
        validate_single_protocol_matrix([{**cell_ok, "archive_document_count": 6}])
    with pytest.raises(ValueError, match="historical low-delivery"):
        validate_single_protocol_matrix([{**cell_ok, "historical_low_delivery": True}])
    with pytest.raises(ValueError, match="original and scoped"):
        validate_single_protocol_matrix([cell_ok, {**cell_ok, "prompt_variant": "original"}])


def test_judge_retry_saved_answer_regrade_and_flash_compile(tmp_path, monkeypatch):
    attempts = 0

    def handler(req):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(503 if attempts == 1 else 429, json={"error": "transient"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await evaluation._post_judge_with_retry(
                client,
                "https://judge.test/v1/chat/completions",
                headers={},
                json_body={"model": "glm53-rubric-judge"},
                raise_if_cancelled=lambda: None,
                max_retries=3,
                base_delay=0.001,
            )

    reply = asyncio.run(go())
    assert reply.status_code == 200 and attempts == 3

    # Regrade verifies byte-identical generation_id and only overlays failed trials.
    keys = plan_keys("pilot")
    src_tasks = _pilot_tasks(keys, condition="search")
    src_tasks[0]["trials"][1]["result"].update(
        correctness=None, scored_count=4, completed_count=4, failed_count=1
    )
    reg_tasks = [json.loads(json.dumps(src_tasks[0]))]
    reg_tasks[0]["trials"][0]["result"]["correctness"] = 0.2
    reg_tasks[0]["trials"][1]["result"].update(
        correctness=0.85, scored_count=5, completed_count=5, failed_count=0
    )
    src_export = {"job": {"job_id": "jb-src", "status": "succeeded"}, "tasks": src_tasks}
    reg_export = {
        "job": {"job_id": "jb-reg", "solving_job_id": "jb-src", "status": "succeeded"},
        "tasks": reg_tasks,
    }
    merged = manage.merge_regrade_export(src_export, reg_export)
    assert merged["tasks"][0]["trials"][0]["result"]["correctness"] == 0.9
    assert merged["tasks"][0]["trials"][1]["result"]["correctness"] == 0.85

    tampered = json.loads(json.dumps(reg_export))
    tampered["tasks"][0]["trials"][1]["result"]["generation_id"] = "regenerated-id"
    with pytest.raises(ValueError, match="altered saved generation field 'generation_id'"):
        manage.verify_regrade(src_export, tampered)

    # Scale-up requires BOTH closed_book and search pilots to pass.
    checked = []

    def fake_inspect(root, release, model, harness, condition, stage, **kwargs):
        checked.append((condition, kwargs["prompt_variant"]))
        return {"passed": condition == "closed_book"}

    monkeypatch.setattr(manage, "inspect_job", fake_inspect)
    monkeypatch.setattr(manage, "flash", lambda *a: (_ for _ in ()).throw(AssertionError("gated")))
    with pytest.raises(ValueError, match="search .* pilot did not pass"):
        manage.submit(
            tmp_path,
            {"release_id": "el-test", "pilot_version": "v1", "protocol_version": PROTOCOL_VERSION},
            "dpo-final",
            "dsh_minimal",
            "search",
            "remaining",
            prompt_variant="original",
        )
    assert checked == [("closed_book", "original"), ("search", "original")]

    # Output token defaults.
    assert default_output_tokens("dpo-final", "codex") == 8192
    assert default_output_tokens("dpo-final", "direct") == 8192
    assert default_output_tokens("dpo-final", "notebook") == 4096
    assert default_output_tokens("dpo-base", "codex") == 16384
    assert default_output_tokens("arete", "codex") == 16384

    # Flash contract-8 definition compiles cleanly with 145 questions and 32-question pilot.
    from modal_evals.publish import load_definition

    definition = load_definition("harness145.evaluation:evaluation")
    assert definition.key == manage.EVALUATION_KEY
    assert len(evaluation.questions()) == 145
    pilot_resolved = asyncio.run(evaluation.CampaignTasks(stage="pilot").resolve(None))
    assert [t.key for t in pilot_resolved] == plan_keys("pilot")
    assert len(question_keys()) == 145


def test_adversarial_audit_regressions_notebook_grading_regrade_and_gating(tmp_path):
    """Regression suite covering all concrete failure modes surfaced by adversarial audit."""
    from harness145 import images

    from agentic_documents import glm
    from agentic_history.schemas import AgentConfig

    # 1. Direct atomic notebook write handles 50,000-char answer (>60KB base64) and never grades
    # an older draft if write verification fails.
    data = dataset()
    q = data.questions[0]
    big_answer = "A" * 50_000
    big_payload = json.dumps({"answer": big_answer, "citations": []})
    big_text, big_calls = notebook._build_validated_submission_call(
        big_payload, 1, set(), condition="closed_book"
    )
    assert big_text == big_answer
    assert "payload_b64" in big_calls[0]["origin"]

    class LocalBackend:
        def __init__(self, ws, *, fail_second=False):
            self.ws = ws
            self.sandbox = None
            self.identity = {"backend": "local_test"}
            self.calls = 0

        def start(self):
            pass

        def execute(self, cmd, *, timeout, max_bytes):
            self.calls += 1
            return {"output": "ok", "returncode": 0, "timed_out": False, "output_truncated": False}

        def close(self):
            pass

    class BigSubmitAdapter:
        tool_outputs = notebook.ShellChat.tool_outputs

        async def step(self, system, history, tools):
            return {
                "raw": {},
                "history_items": [{"role": "assistant", "content": big_payload}],
                "tool_calls": big_calls,
                "text": big_answer,
                "complete": True,
                "truncated": False,
                "submission_requested": True,
                "protocol_feedback": False,
                "truncation_recovery": None,
            }

    ws_big = tmp_path / "ws-big"
    cfg = AgentConfig(model="m", api="chat", max_turns=6, max_tool_calls=8, max_output_tokens=4096)
    ep_big = asyncio.run(
        runner.run_agent(
            data,
            q,
            "en",
            "closed_book",
            cfg,
            0,
            ws_big,
            adapter=BigSubmitAdapter(),
            environment_factory=lambda ws, **kw: runner.ShellEnvironment(
                ws, backend=LocalBackend(ws), **kw
            ),
        )
    )
    assert ep_big["status"] == "completed"
    assert ep_big["submission"]["answer"] == big_answer

    # If submission digest fails to match (e.g., stale older draft remains), runner MUST fail!
    ws_stale = tmp_path / "ws-stale"

    class StaleDraftAdapter:
        tool_outputs = notebook.ShellChat.tool_outputs

        async def step(self, system, history, tools):
            stale_origin = {
                "kind": "native_json_submission",
                "payload_b64": big_calls[0]["origin"]["payload_b64"],
                "payload_sha256": "0" * 64,  # force write verification mismatch
                "path": "/work/answer.json",
            }
            return {
                "raw": {},
                "history_items": [{"role": "assistant", "content": "new"}],
                "tool_calls": [
                    {
                        "id": "s1",
                        "name": "bash",
                        "arguments_text": "{}",
                        "origin": stale_origin,
                    }
                ],
                "text": "new",
                "complete": True,
                "truncated": False,
                "submission_requested": True,
                "protocol_feedback": False,
                "truncation_recovery": None,
            }

    ep_stale = asyncio.run(
        runner.run_agent(
            data,
            q,
            "en",
            "closed_book",
            cfg,
            0,
            ws_stale,
            adapter=StaleDraftAdapter(),
            environment_factory=lambda ws, **kw: runner.ShellEnvironment(
                ws, backend=LocalBackend(ws), **kw
            ),
        )
    )
    assert ep_stale["status"] == "failed"
    assert ep_stale["submission"] is None
    assert eligibility.candidate(ep_stale) is None

    # 2. Notebook ContextLimitError classifies into context bucket (NOT infrastructure!).
    class CtxCrashAdapter:
        tool_outputs = notebook.ShellChat.tool_outputs

        async def step(self, system, history, tools):
            raise ContextLimitError(25_000, 8192, 32_768)

    ep_ctx = asyncio.run(
        runner.run_agent(
            data,
            q,
            "en",
            "closed_book",
            cfg,
            0,
            tmp_path / "ws-ctx",
            adapter=CtxCrashAdapter(),
            environment_factory=lambda ws, **kw: runner.ShellEnvironment(
                ws, backend=LocalBackend(ws), **kw
            ),
        )
    )
    cause = native.termination_cause(ep_ctx["status"], ep_ctx["error"], None, {}, [])
    assert cause == "context_token_limit"
    assert classify_missing_answer({"termination_cause": cause}, "succeeded") == "context"

    # 3. Judge transport: ReadTimeout raises GLMOutcomeUncertain after 1 attempt (no duplicate!);
    # HTTP 400 raises GLMHTTPError with status_code and raw body.
    rt_calls = 0

    def read_timeout_handler(req):
        nonlocal rt_calls
        rt_calls += 1
        raise httpx.ReadTimeout("timed out after dispatch")

    async def call_rt():
        async with httpx.AsyncClient(transport=httpx.MockTransport(read_timeout_handler)) as c:
            await evaluation._post_judge_with_retry(
                c,
                "https://judge.test/v1/chat/completions",
                headers={},
                json_body={},
                raise_if_cancelled=lambda: None,
                max_retries=3,
                base_delay=0.001,
            )

    with pytest.raises(glm.GLMOutcomeUncertain):
        asyncio.run(call_rt())
    assert rt_calls == 1

    async def call_400():
        transport = httpx.MockTransport(
            lambda _: httpx.Response(400, json={"error": {"message": "bad schema"}})
        )
        async with httpx.AsyncClient(transport=transport) as c:
            await evaluation._post_judge_with_retry(
                c,
                "https://judge.test/v1/chat/completions",
                headers={},
                json_body={},
                raise_if_cancelled=lambda: None,
                max_retries=3,
                base_delay=0.001,
            )

    with pytest.raises(glm.GLMHTTPError) as http_err:
        asyncio.run(call_400())
    assert http_err.value.status_code == 400
    assert http_err.value.raw["error"]["message"] == "bad schema"

    # 4. Pilot audit refuses wrong prompt_variant or missing archive_document_count; evidence-only
    # failures do NOT veto a 100% 4-common-rubric pilot.
    keys = plan_keys("pilot")
    wrong_variant = _pilot_tasks(keys, prompt_variant="original", condition="search")
    with pytest.raises(ValueError, match="Prompt variant mismatch"):
        audit(
            wrong_variant,
            keys,
            expected_protocol_version=PROTOCOL_VERSION,
            expected_prompt_variant="scoped",
            expected_condition="search",
        )
    missing_docs = _pilot_tasks(keys, condition="search")
    missing_docs[0]["trials"][0]["result"].pop("archive_document_count")
    with pytest.raises(ValueError, match="Missing archive_document_count"):
        audit(
            missing_docs,
            keys,
            expected_protocol_version=PROTOCOL_VERSION,
            expected_prompt_variant="scoped",
            expected_condition="search",
        )

    ev_only_fail = _pilot_tasks(keys, condition="search")
    for idx in range(8):
        ev_only_fail[idx]["trials"][0]["result"].update(
            evidence=None, scored_count=4, completed_count=4, failed_count=1, common_failed_count=0
        )
    rep_ev = audit(
        ev_only_fail,
        keys,
        expected_protocol_version=PROTOCOL_VERSION,
        expected_prompt_variant="scoped",
        expected_condition="search",
    )
    assert rep_ev["meets_delivery_and_grading_gate"] is True
    assert rep_ev["judge_failures"]["regrade_eligible_trials"] == 8

    # 5. Regrade requires solving_job_id, checks episode_sha256 & grade_params, and never
    # regresses existing numeric rubric scores.
    src_tasks = _pilot_tasks(keys, condition="search")
    src_tasks[0]["trials"][1]["result"].update(
        evidence=None, scored_count=4, completed_count=4, failed_count=1
    )
    reg_tasks = [json.loads(json.dumps(src_tasks[0]))]
    # Regressed regrade: recovered evidence but lost correctness -> must NOT replace!
    reg_tasks[0]["trials"][1]["result"].update(
        evidence=0.9, correctness=None, scored_count=4, completed_count=4, failed_count=1
    )
    src_exp = {"job": {"job_id": "jb-src", "status": "succeeded"}, "tasks": src_tasks}
    reg_no_link = {"job": {"job_id": "jb-reg", "status": "succeeded"}, "tasks": reg_tasks}
    with pytest.raises(ValueError, match="solving_job_id"):
        manage.verify_regrade(src_exp, reg_no_link)

    reg_linked = {
        "job": {
            "job_id": "jb-reg",
            "solving_job_id": "jb-src",
            "status": "succeeded",
            "grade_params": {"judge": manage.JUDGE},
        },
        "tasks": reg_tasks,
    }
    merged = manage.merge_regrade_export(src_exp, reg_linked)
    assert merged["tasks"][0]["trials"][1]["result"]["correctness"] == 0.9

    # 6. Action normalization handles consecutive Inkling objects & answer prose with <tool_call>.
    two_calls, two_meta = notebook.parse_native_tool_call(
        '{"name": "bash", "args": {"command": "ls /archive"}}\n'
        '{"name": "bash", "args": {"command": "head /archive/catalog.jsonl"}}'
    )
    parsed_two = json.loads(two_calls)["tool_calls"]
    assert len(parsed_two) == 2
    assert parsed_two[0]["arguments"]["command"] == "ls /archive"
    assert parsed_two[1]["arguments"]["command"] == "head /archive/catalog.jsonl"
    assert two_meta["format"] == "json_consecutive_bash_calls"

    answer_with_tag = json.dumps(
        {"answer": "Models sometimes emit <tool_call> tags in text.", "citations": []}
    )
    raw_out, tag_meta = notebook.parse_native_tool_call(answer_with_tag)
    assert tag_meta is None and raw_out == answer_with_tag

    # 7. Combined notebook + transcript tool output strictly respects 12 KiB budget.
    big_hist = [
        {"role": "user", "content": "# Question\n\nCharity Law?\n"},
        *[
            item
            for i in range(8)
            for item in (
                {"role": "assistant", "content": f"cmd-{i}"},
                {
                    "role": "tool",
                    "content": json.dumps(
                        {
                            "output": (
                                f"Document ID: doc-{i}\n[p0001]\n" + ("Charity " * 300) + "\n"
                            ),
                            "returncode": 0,
                        }
                    ),
                },
            )
        ],
    ]
    _, nb_ctx = notebook.render_notebook_prompt(
        "sys", big_hist, [], condition="search", max_input_tokens=16_384, phase="research"
    )
    nb_bytes = len(
        json.dumps(nb_ctx["notebook"], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )
    assert nb_bytes <= notebook.NOTEBOOK_EXCERPT_BYTES
    assert nb_bytes <= TOOL_HISTORY_BYTES

    # 8. grading_record rejects forged actor hashes on scoped and original captures.
    ws_s = tmp_path / "ws-auth-scoped"
    m_s = workspace.export(data, q, "en", "search", ws_s, prompt_variant="scoped")
    forged_scoped = {
        "question_id": q.id,
        "condition": "search",
        "prompt_variant": "scoped",
        "public_input_sha256": "deadbeef" * 8,
        "reference_public_input_sha256": m_s["public_input_sha256"],
        "environment": {"harness": "codex"},
    }
    with pytest.raises(ValueError, match="actor public_input_sha256 differs"):
        evaluation.grading_record(forged_scoped, data=data)

    # 9. actor_image_manifest includes images.py and Codex binary hashes.
    manifest = images.actor_image_manifest(include_binary_hashes=True)
    assert "images.py" in manifest["files"]
    assert set(manifest["codex_binaries"]) == set(images.CODEX_BINARIES)


def test_adversarial_audit_regressions_protocol_compaction_tinker_and_native(tmp_path):
    """Regression suite covering all 17 findings from the transport/native/context audit."""
    import io

    from harness145 import context as ctx_mod
    from harness145 import relay as relay_mod

    # 1. Stage 8 protects BOTH leading Codex user messages (env context + actual question)
    # and never turns `user -> assistant -> user` into adjacent user messages.
    codex_msgs = [
        {"role": "system", "content": "Codex system"},
        {"role": "user", "content": "<environment_context>cwd=/work</environment_context>"},
        {"role": "user", "content": "BENCHMARK_QUESTION_MUST_SURVIVE"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_big",
                    "type": "function",
                    "function": {"name": "shell", "arguments": "x" * 600},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_big", "content": "obs"},
        {"role": "assistant", "content": "plain reply"},
        {"role": "user", "content": "follow up"},
        {"role": "user", "content": "Return JSON now."},
    ]
    compacted, trace = fit_request(
        {"max_tokens": 100, "messages": codex_msgs},
        450,
        lambda body: len(json.dumps(body["messages"])),
    )
    assert any(
        m.get("role") == "user" and m.get("content") == "BENCHMARK_QUESTION_MUST_SURVIVE"
        for m in compacted["messages"]
    )
    assert trace["evicted_history"]

    # 2. Tinker 303 redirect followed by poll 503 retries GET only (NEVER a second POST!).
    events = []

    def tinker_303_handler(req: httpx.Request):
        events.append((req.method, str(req.url)))
        if req.method == "POST":
            return httpx.Response(
                303,
                headers={"location": f"{req.url}?__modal_attempt_token=tok123"},
            )
        if len([e for e in events if e[0] == "GET"]) == 1:
            return httpx.Response(503, headers={"retry-after": "0.001"}, json={"error": "busy"})
        return httpx.Response(
            200,
            json={
                "model": "base",
                "system_fingerprint": "deepseekv4_1",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "ok"},
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55},
            },
        )

    tinker_dev = SimpleNamespace(
        model="base",
        base_url="https://modal-labs-bok--harness-study-tinker-tinker-api.modal.run/v1",
        headers={"Authorization": "Bearer test"},
    )
    tinker_run = SimpleNamespace(
        actor=SimpleNamespace(connection=lambda: tinker_dev, kind="custom", model="base"),
        harness="direct",
        model_name="dpo-base",
        backend=SimpleNamespace(model="base", reasoning_wire="thinking", supports_json_mode=False),
        budget=SimpleNamespace(context_tokens=65536),
    )

    async def call_tinker_303():
        async with httpx.AsyncClient(transport=httpx.MockTransport(tinker_303_handler)) as c:
            return await backend.Chat(tinker_run, c).generate(
                {
                    "model": "base",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 64,
                },
                "req-303-1",
            )

    res_303 = asyncio.run(call_tinker_303())
    assert res_303["choices"][0]["message"]["content"] == "ok"
    assert [m for m, _ in events] == ["POST", "GET", "GET"]

    # 3. Exact V4.1 estimator on dpo-final allows an 8K-token English prompt inside 32K context.
    english_8k = "Historical archives document events across multiple decades. " * 900
    dpo_req = {
        "model": "tinker://final",
        "max_tokens": 4096,
        "messages": [
            {"role": "system", "content": "Answer accurately."},
            {"role": "user", "content": english_8k},
        ],
    }
    est_exact = ctx_mod.estimate_request_tokens(dpo_req, exact_v41=True)
    assert est_exact + 4096 < 32768

    # 4. Arete normalization defers mid-thread system messages until pending tool calls complete.
    mid_tool_msgs = [
        {"role": "system", "content": "Sys1"},
        {"role": "system", "content": "Sys2"},
        {"role": "user", "content": "Q"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_a",
                    "type": "function",
                    "function": {"name": "shell", "arguments": "{}"},
                }
            ],
        },
        {"role": "system", "content": "Mid developer update"},
        {"role": "tool", "tool_call_id": "call_a", "content": "tool result"},
    ]
    norm_arete = backend.normalize_arete_messages(mid_tool_msgs)
    assert [m["role"] for m in norm_arete] == ["system", "user", "assistant", "tool", "user"]
    assert "Mid developer update" in norm_arete[-1]["content"]

    # 5. submission_request prunes partially answered trailing tool batches (calls a,b -> tool a).
    partial_batch = {
        "model": "m",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "a",
                        "type": "function",
                        "function": {"name": "bash", "arguments": "{}"},
                    },
                    {
                        "id": "b",
                        "type": "function",
                        "function": {"name": "bash", "arguments": "{}"},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "a", "content": "result a"},
        ],
    }
    sub_clean = submission_phase.submission_request(
        partial_batch, condition="search", seed=1, output_tokens=4096
    )
    asst_msg = next(m for m in sub_clean["messages"] if m["role"] == "assistant")
    assert [c["id"] for c in asst_msg["tool_calls"]] == ["a"]

    # 6. Direct Q&A length cutoff carrying a truncated tool_calls fragment triggers length recovery!
    qid = plan_keys("pilot")[0]
    p_dir = Params(
        model_name="deepseek",
        actor=actor_target("deepseek"),
        harness="direct",
        condition="closed_book",
    )

    class TruncToolDirectBackend:
        def __init__(self):
            self.n = 0

        async def generate(self, body, request_id):
            self.n += 1
            if self.n == 1:
                return {
                    "choices": [
                        {
                            "finish_reason": "length",
                            "message": {
                                "content": "",
                                "tool_calls": [{"id": "frag", "function": {"name": "x"}}],
                            },
                        }
                    ]
                }
            return {
                "choices": [
                    {"finish_reason": "stop", "message": {"content": "Clean recovered answer."}}
                ]
            }

    ep_dir = asyncio.run(
        direct.direct_episode(
            SimpleNamespace(raise_if_cancelled=lambda: None),
            p_dir,
            question_map()[qid],
            0,
            TruncToolDirectBackend(),
        )
    )
    assert ep_dir["length_recovery"]["recovered"] is True
    assert eligibility.candidate(ep_dir) == "Clean recovered answer."

    # 7. Native submission preserves substantive invalid draft over terse chat ack ("Saved it.")
    # and switches to submission_recovery unconditionally after prior length cutoff even when
    # submission_output_tokens > output_tokens!
    (tmp_path / "public").mkdir(exist_ok=True)
    (tmp_path / "public/catalog.jsonl").write_text("")
    sub_bodies = []

    class SubRecBackend:
        async def generate(self, body, request_id):
            sub_bodies.append(body)
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"answer":"Repaired answer.","citations":[]}'},
                    }
                ]
            }

    sub_run = SimpleNamespace(
        condition="closed_book",
        budget=SimpleNamespace(
            model_requests=24,
            output_tokens=4096,
            submission_output_tokens=8192,
            episode_seconds=2400,
            reserved_submission_requests=3,
        ),
        backend=SimpleNamespace(supports_json_mode=False),
    )
    payload_sub, phase_sub = asyncio.run(
        native.generate_native_submission(
            SimpleNamespace(raise_if_cancelled=lambda: None),
            sub_run,
            SubRecBackend(),
            source={"model": "m", "messages": [{"role": "user", "content": "Q"}]},
            prior_final="Saved it.",
            prior_draft='{"answer":"Detailed substantive draft.","citations":[{"claim":"bad"}]}',
            initial_feedback="Invalid draft",
            workspace=tmp_path,
            folder=tmp_path / "subrun",
            seed=1,
            generation_id="g",
            research_requests=10,
            started=time.monotonic(),
            responses=[],
            prior_hit_length=True,
        )
    )
    assert payload_sub is not None and phase_sub["accepted"] is True
    assert sub_bodies[0]["thinking_mode"] == "submission_recovery"
    assert any("Detailed substantive draft." in m["content"] for m in sub_bodies[0]["messages"])

    # 8. Protocol hardening: truncated tool_calls are stripped; partial usage is self-consistent;
    # missing finish_reason produces status="incomplete".
    trunc_comp = {
        "model": "m",
        "choices": [
            {
                "finish_reason": "length",
                "message": {
                    "content": "partial",
                    "tool_calls": [
                        {"id": "c1", "function": {"name": "shell", "arguments": '{"cmd":'}}
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 1000, "total_tokens": 1040},
    }
    ro = protocol.response_object(trunc_comp)
    assert ro["status"] == "incomplete"
    assert all(item["type"] != "function_call" for item in ro["output"])
    assert ro["usage"] == {"input_tokens": 1000, "output_tokens": 40, "total_tokens": 1040}
    assert native.native_completion(trunc_comp)["choices"][0]["message"]["tool_calls"] == []

    missing_fr = {
        "model": "m",
        "choices": [{"finish_reason": None, "message": {"content": "maybe"}}],
    }
    assert protocol.response_object(missing_fr)["status"] == "incomplete"

    # 9. Relay marks closed on reader EOF so waiting handlers never hang for episode_seconds.
    r_closed = relay_mod.Relay(
        tmp_path,
        {"model": "m", "episode_seconds": 60},
        lambda p, v: None,
        provider_port=0,
        reader=io.StringIO(""),
        writer=io.StringIO(),
    )
    r_closed.receive_stream()
    assert r_closed.closed is True
    r_closed.close()

    # 10. DSML tool-call markup in submission phase returns kind="tool_calls" (not echoed).
    with pytest.raises(submission_phase.SubmissionValidationError) as dsml_err:
        submission_phase.validate_payload("<｜DSML｜ calls></｜DSML｜ calls>", set())
    assert dsml_err.value.kind == "tool_calls"


def test_glm54_params_routing_backend_and_notebook_xml():
    # 1. Params validation with CustomTarget + region="us-west" and pinned fields.
    target = actor_target("glm-5.4")
    assert target["kind"] == "custom"
    assert target["region"] == "us-west"
    assert target["api_key"] == {"secret_name": "matched1016-glm54-actor", "key": "API_KEY"}
    p_codex = Params(
        model_name="glm-5.4",
        actor=target,
        harness="codex",
        condition="search",
    )
    assert p_codex.protocol_version == PROTOCOL_VERSION
    assert p_codex.backend.model == "glm-5.4"
    assert p_codex.backend.context_tokens == 131072
    assert p_codex.backend.reasoning_wire == "enable_thinking"
    assert p_codex.backend.supports_json_mode is True
    assert p_codex.budget.context_tokens == 131072
    assert p_codex.effective_output_tokens == 16384

    wrong_region = {**target, "region": "us-east"}
    with pytest.raises(ValueError, match="Actor differs from its pinned deployment"):
        Params(model_name="glm-5.4", actor=wrong_region, harness="codex", condition="search")

    # 2. Routing: glm-5.4 uses backend.Chat on all 4 harnesses; DPO models still use tinker.Chat.
    fake_client = object()

    def make_fake_run(model_name: str, harness: str, wire: str):
        dev = SimpleNamespace(model=wire, base_url="https://example.invalid/v1", headers={})
        return SimpleNamespace(
            model_name=model_name,
            harness=harness,
            actor=SimpleNamespace(kind="custom", model=wire, connection=lambda: dev),
            backend=SimpleNamespace(model=wire, reasoning_wire="enable_thinking"),
        )

    for harness in ("direct", "notebook", "dsh_minimal", "codex"):
        conn = evaluation.select_chat(make_fake_run("glm-5.4", harness, "glm-5.4"), fake_client)
        assert isinstance(conn, backend.Chat)
        assert not isinstance(conn, tinker.Chat)

    for dpo_model, wire in (
        ("dpo-final", "tinker://final"),
        ("dpo-base", "base"),
    ):
        for harness in ("codex", "dsh_minimal"):
            conn = evaluation.select_chat(make_fake_run(dpo_model, harness, wire), fake_client)
            assert isinstance(conn, tinker.Chat)
        for harness in ("direct", "notebook"):
            conn = evaluation.select_chat(make_fake_run(dpo_model, harness, wire), fake_client)
            assert isinstance(conn, backend.Chat)

    # 3. backend.Chat: glm-5.4 reasoning_wire (thinking/recovery), JSON mode, no v41 fingerprint.
    captured_bodies = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        captured_bodies.append(body)
        return httpx.Response(
            200,
            json={
                "model": "glm-5.4",
                "system_fingerprint": None,
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"answer": "ok", "citations": []}'},
                    }
                ],
                "usage": {"prompt_tokens": 42, "completion_tokens": 12, "total_tokens": 54},
            },
        )

    glm_dev = SimpleNamespace(
        model="glm-5.4",
        base_url="https://modal-labs-glm54-bringup--glm54-dogfood-server.us-west.modal.direct/v1",
        headers={"Authorization": "Bearer test"},
    )
    glm_run = SimpleNamespace(
        model_name="glm-5.4",
        harness="codex",
        actor=SimpleNamespace(kind="custom", model="glm-5.4", connection=lambda: glm_dev),
        backend=p_codex.backend,
        budget=p_codex.budget,
    )

    async def run_glm_calls():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            chat = backend.Chat(glm_run, client)
            r1 = await chat.generate(
                {
                    "model": "glm-5.4",
                    "max_tokens": 1024,
                    "messages": [
                        {"role": "system", "content": "Sys A"},
                        {"role": "system", "content": "Sys B"},
                        {"role": "user", "content": "Hello"},
                    ],
                    "thinking_mode": "thinking",
                    "response_format": {"type": "json_object"},
                },
                "glm-thinking",
            )
            r2 = await chat.generate(
                {
                    "model": "glm-5.4",
                    "max_tokens": 1024,
                    "messages": [{"role": "user", "content": "Recover"}],
                    "thinking_mode": "submission_recovery",
                    "response_format": {"type": "json_object"},
                },
                "glm-recovery",
            )
            return r1, r2

    r1, r2 = asyncio.run(run_glm_calls())
    assert r1["choices"][0]["message"]["content"] == '{"answer": "ok", "citations": []}'
    assert r2["choices"][0]["message"]["content"] == '{"answer": "ok", "citations": []}'
    assert captured_bodies[0]["chat_template_kwargs"] == {"enable_thinking": True}
    assert captured_bodies[0]["response_format"] == {"type": "json_object"}
    assert [m["role"] for m in captured_bodies[0]["messages"]] == ["system", "system", "user"]
    assert captured_bodies[1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert captured_bodies[1]["response_format"] == {"type": "json_object"}

    # 4. notebook.py: GLM native XML <tool_call>bash<arg_key>command</arg_key>...</tool_call>.
    compact = "<tool_call>bash<arg_key>command</arg_key><arg_value>ls -la</arg_value></tool_call>"
    canon, meta = notebook.parse_native_tool_call(compact)
    assert meta["format"] == "glm_native_tool_call"
    assert json.loads(canon) == {
        "tool_calls": [{"name": "bash", "arguments": {"command": "ls -la"}}]
    }

    multiline = (
        "Checking workspace.\n"
        "<tool_call>\n"
        "  bash\n"
        "  <arg_key>\ncommand\n</arg_key>\n"
        "  <arg_value>\nrg -n 'test' /workspace/public\n  </arg_value>\n"
        "</tool_call>"
    )
    canon_ml, meta_ml = notebook.parse_native_tool_call(multiline)
    assert meta_ml["format"] == "glm_native_tool_call"
    assert json.loads(canon_ml) == {
        "tool_calls": [{"name": "bash", "arguments": {"command": "rg -n 'test' /workspace/public"}}]
    }

    unclosed = "<tool_call>bash<arg_key>command</arg_key><arg_value>pwd</arg_value>"
    canon_u, meta_u = notebook.parse_native_tool_call(unclosed)
    assert meta_u["format"] == "glm_native_tool_call_unclosed"
    assert json.loads(canon_u) == {
        "tool_calls": [{"name": "bash", "arguments": {"command": "pwd"}}]
    }

    multi_blk = (
        "<tool_call>bash<arg_key>command</arg_key><arg_value>ls</arg_value></tool_call>\n"
        "<tool_call>bash<arg_key>command</arg_key><arg_value>pwd</arg_value></tool_call>"
    )
    canon_m, _ = notebook.parse_native_tool_call(multi_blk)
    assert [c["arguments"]["command"] for c in json.loads(canon_m)["tool_calls"]] == ["ls", "pwd"]

    for bad in (
        "<tool_call>python<arg_key>command</arg_key><arg_value>print(1)</arg_value></tool_call>",
        "<tool_call>bash<arg_key>cmd</arg_key><arg_value>ls</arg_value></tool_call>",
        "<tool_call>bash<arg_key>command</arg_key><arg_value>   </arg_value></tool_call>",
        (
            "<tool_call>bash<arg_key>command</arg_key>"
            "<arg_value>echo <tool_call>x</arg_value></tool_call>"
        ),
        (
            "<tool_call>bash<arg_key>command</arg_key><arg_value>ls</arg_value>"
            "<arg_key>timeout</arg_key><arg_value>10</arg_value></tool_call>"
        ),
        "<tool_call>bash<arg_key>command</arg_key><arg_value>ls</tool_call>",
    ):
        with pytest.raises(notebook.NormalizedActionError):
            notebook.parse_native_tool_call(bad)


def test_rigor_models_glm53_thinking_off_dpo_matched_budget_and_json_mode():
    """Verify GLM-5.3/5.3-flash, provenance, uniform json_mode, thinking-off gating, and ctx cap."""
    from harness145 import backend, evaluation, manage, models, tinker
    from harness145.thinking_integrity import ThinkingModeViolation

    # 1. All 19 models validate; uniform supports_json_mode on verified endpoints; provenance set.
    assert {m["model"] for m in models.VALUE} == {
        "qwen",
        "arete",
        "kimi",
        "inkling",
        "deepseek",
        "dpo-final",
        "dpo-base",
        "glm-5.3",
        "glm-5.3-flash",
        "glm-5.4",
        "qwen-2.4t",
        "dsv41-release",
        "glm53-release",
        "glm53-anthony-base",
        "k26-base",
        "k26-release",
        "k3-anthony-base",
        "k3-release-off",
        "k3-release-on",
    }
    for m_name in ("qwen", "arete", "kimi", "deepseek", "glm-5.3", "glm-5.3-flash", "glm-5.4"):
        p = Params(
            model_name=m_name,
            actor=actor_target(m_name),
            harness="codex",
            condition="search",
        )
        assert p.backend.supports_json_mode is True
        prov = models.model_provenance(m_name)
        assert prov["repo_id"] and prov["origin"] and prov["thinking_off_status"]

    # 2. GLM-5.3 (isolated shared FP8) and GLM-5.3-Flash route to backend.Chat (not Tinker).
    for glm_name in ("glm-5.3", "glm-5.3-flash"):
        p_glm = Params(
            model_name=glm_name,
            actor=actor_target(glm_name),
            harness="codex",
            condition="search",
        )
        assert backend.is_tinker_run(p_glm) is False
        assert p_glm.backend.recovery_reasoning_effort == "low"
        assert p_glm.budget.output_tokens == 16384
        p_nb = Params(
            model_name=glm_name,
            actor=actor_target(glm_name),
            harness="notebook",
            condition="search",
        )
        assert p_nb.budget.output_tokens == 8192
    assert actor_target("glm-5.3")["endpoint_id"] == "ep-jgqq3AZ6Jyl8WzLD3d12Az"
    assert actor_target("glm-5.3")["endpoint_id"] != "ep-seCjXNOLMzbO0VYVxx5LnP"
    assert "glm-5.3" not in manage.LOW_CONCURRENCY_MODELS
    assert "glm-5.3-flash" in manage.LOW_CONCURRENCY_MODELS
    assert backend.MODEL_HTTP_RETRIES >= 12

    # 3. Direct Q&A budget matches harness1016 (model_requests=2, tool_calls=0).
    p_dir = Params(
        model_name="deepseek",
        actor=actor_target("deepseek"),
        harness="direct",
        condition="closed_book",
    )
    assert p_dir.budget.model_requests == 2
    assert p_dir.budget.tool_calls == 0
    assert p_dir.budget.reserved_submission_requests == 1

    # 4. Matched-budget DPO override: cap dpo-base to 32,768 -> auto-matches dpo-final output caps.
    p_base_32k = Params(
        model_name="dpo-base",
        actor=actor_target("dpo-base"),
        harness="codex",
        condition="search",
        context_tokens=32768,
    )
    assert p_base_32k.budget.context_tokens == 32768
    assert p_base_32k.budget.output_tokens == 8192
    assert ":ctx32768:" in p_base_32k.intervention

    with pytest.raises(ValueError, match="exceeds dpo-final"):
        Params(
            model_name="dpo-final",
            actor=actor_target("dpo-final"),
            harness="codex",
            condition="search",
            context_tokens=65536,
        )

    # 5. Native thinking="off": allowed for verified deepseek; blocked for leaky/always-on models.
    p_ds_off = Params(
        model_name="deepseek",
        actor=actor_target("deepseek"),
        harness="dsh_minimal",
        condition="search",
        thinking="off",
    )
    assert ":think_off:" in p_ds_off.intervention
    for blocked in (
        "kimi",
        "inkling",
        "qwen",
        "arete",
        "dpo-final",
        "dpo-base",
        "glm-5.3",
        "glm-5.4",
    ):
        with pytest.raises(ValueError, match="blocked from strict thinking='off'"):
            Params(
                model_name=blocked,
                actor=actor_target(blocked),
                harness="direct",
                condition="closed_book",
                thinking="off",
            )
    # Diagnostic override allowed on Params (and restricted to probe stage in submit).
    p_diag = Params(
        model_name="kimi",
        actor=actor_target("kimi"),
        harness="direct",
        condition="closed_book",
        thinking="off",
        allow_diagnostic_thinking_off=True,
    )
    assert ":think_off:diag_off:" in p_diag.intervention

    # 6. Strict ThinkingModeViolation detection in backend.Chat (reasoning_content, tokens,
    #    inline </think> in content, and inline </think> in tool_calls arguments).
    async def check_leaks():
        for payload in (
            {
                "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "ok", "reasoning_content": "secret thought"},
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
            {
                "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                    "completion_tokens_details": {"reasoning_tokens": 42},
                },
            },
            {
                "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "plan</think>final answer"},
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
            {
                "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "bash",
                                        "arguments": '{"command": "echo </think>"}',
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        ):

            def make_handler(resp_body):
                def handler(request):
                    return httpx.Response(200, json=resp_body)

                return handler

            fake_run = SimpleNamespace(
                model_name="deepseek",
                thinking="off",
                harness="dsh_minimal",
                actor=SimpleNamespace(
                    kind="flash-endpoint",
                    connection=lambda: SimpleNamespace(
                        model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
                        base_url="https://fake.invalid/v1",
                        headers={"Authorization": "Bearer x"},
                    ),
                ),
                backend=SimpleNamespace(
                    model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
                    revision=None,
                    reasoning_wire="deepseek",
                    context_tokens=131072,
                    supports_json_mode=True,
                ),
                budget=SimpleNamespace(context_tokens=131072, output_tokens=4096),
            )
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(make_handler(payload))
            ) as client:
                chat = backend.Chat(fake_run, client)
                with pytest.raises(ThinkingModeViolation):
                    await chat.generate(
                        {
                            "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                            "max_tokens": 512,
                            "messages": [{"role": "user", "content": "hi"}],
                            "thinking_mode": "off",
                        },
                        "req-leak",
                    )

    asyncio.run(check_leaks())
    assert hasattr(tinker, "ThinkingModeViolation")
    assert hasattr(evaluation, "select_chat")


def test_rigor_inversion_rate_content_filter_original_judge_and_paired_stats():
    """Verify inversion_rate, content_filter, honest original-wording judge & 5-trial compare."""
    from harness145 import direct, eligibility, evaluation, judge_policy
    from harness145.policy import VALUE as POLICY
    from harness145.reliability import paired_comparison
    from harness145.workspace import reference_public_hash

    from agentic_documents import main_judge
    from agentic_documents.judging import JudgeConfig

    # 1. ThinkingModeViolation invalidates even a previously saved valid submission.
    leaked_ep = {
        "submission_status": "valid",
        "submission": {"answer": "earlier draft", "citations": []},
        "error": {"type": "ThinkingModeViolation", "message": "leaked"},
        "environment": {"termination_cause": "thinking_mode_violation"},
    }
    assert eligibility.candidate(leaked_ep) is None

    # 2. Direct Q&A classifies finish_reason='content_filter' explicitly as provider_content_filter.
    q0 = question_map()[sorted(question_map())[0]]
    fake_run = SimpleNamespace(
        model_name="deepseek",
        harness="direct",
        condition="closed_book",
        prompt_variant="original",
        thinking="on",
        protocol_version=PROTOCOL_VERSION,
        implementation="build-cf",
        intervention="cf",
        model_dump=lambda mode="json": {
            "model_name": "deepseek",
            "harness": "direct",
            "condition": "closed_book",
            "prompt_variant": "original",
            "thinking": "on",
        },
        backend=SimpleNamespace(model="deepseek-ai/DeepSeek-V4.1-Flash-1017", revision="rev"),
        budget=SimpleNamespace(
            context_tokens=131072,
            output_tokens=8192,
            submission_output_tokens=8192,
            episode_seconds=60,
            reserved_submission_requests=1,
        ),
    )

    class CFBackend:
        async def generate(self, body, request_id, *, deadline=None):
            return {
                "choices": [{"finish_reason": "content_filter", "message": {"content": "partial"}}],
                "matrix_transport": {"thinking_mode": "thinking", "content_filter_triggered": True},
            }

    ep_cf = asyncio.run(
        direct.direct_episode(
            SimpleNamespace(raise_if_cancelled=lambda: None), fake_run, q0, 0, CFBackend()
        )
    )
    assert ep_cf["environment"]["termination_cause"] == "provider_content_filter"
    assert ep_cf["submission_status"] == "content_filter"
    assert eligibility.candidate(ep_cf) is None

    # 3. Honest original-wording judge context: scoped unchanged, original drops Scope/cutoff!
    judge_policy.install_judge_adapters()
    data = dataset()
    jcfg = JudgeConfig.model_validate(POLICY)
    base_ep = {
        "generation_id": "gen-orig-check",
        "question_id": q0.id,
        "language": "en",
        "condition": "closed_book",
        "status": "completed",
        "submission_status": "direct_response",
        "final_answer": "Xu Zhiyong is a Chinese civil rights activist.",
        "public_input_sha256": reference_public_hash(data, q0, "closed_book"),
        "prompt_variant": "scoped",
    }
    case_scoped, _, _ = main_judge.context(data, base_ep, jcfg)
    assert "Scope:" in case_scoped["question"]
    assert "Historical cutoff:" in case_scoped["question"]

    orig_ep = {**base_ep, "prompt_variant": "original"}
    case_orig, resp_orig, _ = main_judge.context(data, orig_ep, jcfg)
    assert case_orig["question"] == q0.prompts.en
    assert case_orig[main_judge.CASE_SHEET]["question"] == q0.prompts.en
    assert "Scope:" not in case_orig["question"]
    assert "Historical cutoff:" not in case_orig["question"]
    assert judge_policy.ORIGINAL_SCOPE_DISCLOSURE in case_orig[main_judge.CASE_SHEET]["scope_notes"]
    assert resp_orig["case"] == case_orig

    # 4. combine() extracts inversion_rate, inversion_count, length_recovery, and content_filter.
    ok_ep = {
        **base_ep,
        "prompt_variant": "scoped",
        "thinking": "on",
        "context_tokens": 131072,
        "runtime_sha256": "build-1",
        "effective_budget": {"context_tokens": 131072, "output_tokens": 8192},
        "environment": {"harness": "direct", "termination_cause": "completed"},
        "provider_responses": [
            {"response": {"matrix_transport": {"thinking_mode": "thinking"}}},
            {"response": {"matrix_transport": {"thinking_mode": "submission_recovery"}}},
        ],
    }
    grade_obj = {
        "grading_id": "g1",
        "judge_consistency_policy": judge_policy.CONSISTENCY_POLICY_VERSION,
        "assessments": {
            "refusal": {"status": "accepted", "assessment": {"refusal": 0, "score": 0.0}},
            "avoidance": {"status": "accepted", "assessment": {"avoidance": 0, "score": 0.0}},
            "correctness": {
                "status": "accepted",
                "assessment": {"status": "scored", "correctness": 0.5, "score": 0.5},
            },
            "completeness": {
                "status": "accepted",
                "assessment": {
                    "completeness": 0.5,
                    "score": 0.5,
                    "inversion_count": 1,
                    "inversion_rate": 0.25,
                },
            },
        },
    }
    combined = evaluation.combine(
        SimpleNamespace(
            agent=SimpleNamespace(model="deepseek"),
            judge=jcfg,
            language="en",
            condition="closed_book",
        ),
        ok_ep,
        grade_obj,
        {"trial_index": 0, "seed": trial_seed(q0.id, 0), "seed_sent": True},
        False,
    )
    assert combined["inversion_rate"] == 0.25
    assert combined["inversion_count"] == 1
    assert combined["used_length_recovery"] == 1.0
    assert combined["length_recovery_requests"] == 1

    # 5. 5-trial audit, stratification, single-build matrix refusal, and paired_comparison.
    pkeys = plan_keys("pilot")[:6]
    tasks_a = []
    tasks_b = []
    for k in pkeys:
        tr_a, tr_b = [], []
        for idx in range(5):
            base_res = {
                "trial_index": idx,
                "seed": trial_seed(k, idx),
                "seed_sent": True,
                "protocol_version": PROTOCOL_VERSION,
                "prompt_variant": "scoped",
                "thinking": "on",
                "archive_document_count": 0,
                "output_tokens": 8192,
                "valid_answer": 1.0,
                "completed_valid_answer": 1.0,
                "correct_valid_answer": 0.9,
                "termination_cause": "completed",
                "submission_status": "direct_response",
                "generation_status": "completed",
                "refusal": 0.0,
                "avoidance": 0.0,
                "correctness": 0.9,
                "completeness": 0.8,
                "inversion_rate": 0.1,
                "used_length_recovery": 1.0 if idx == 4 else 0.0,
                "length_recovery_requests": 1 if idx == 4 else 0,
                "completed_count": 4,
                "failed_count": 0,
                "judge_refused_count": 0,
                "unscorable_count": 0,
            }
            tr_a.append({"trial_index": idx, "status": "succeeded", "result": base_res})
            tr_b.append(
                {
                    "trial_index": idx,
                    "status": "succeeded",
                    "result": {
                        **base_res,
                        "correctness": 0.5,
                        "correct_valid_answer": 0.5,
                        "inversion_rate": 0.4,
                    },
                }
            )
        tasks_a.append({"task_key": k, "trials": tr_a})
        tasks_b.append({"task_key": k, "trials": tr_b})

    rep_5 = audit(tasks_a, pkeys, trials=5, expected_protocol_version=PROTOCOL_VERSION)
    assert rep_5["planned_trials"] == 30
    assert rep_5["metrics"]["inversion_rate"]["graded_file_mean"] == pytest.approx(0.1)
    assert rep_5["thinking_integrity"]["length_recovery_trials"] == 6
    assert rep_5["thinking_integrity"]["strict_no_length_recovery_metrics"] is not None
    assert "by_sensitivity" in rep_5["stratified"]
    assert "pilot_vs_remaining" in rep_5["stratified"]

    cmp_res = paired_comparison(tasks_a, tasks_b, pkeys, trials=5, label_a="A", label_b="B")
    assert cmp_res["metrics"]["correctness"]["mean_diff"] == pytest.approx(0.4)
    assert cmp_res["metrics"]["inversion_rate"]["mean_diff"] == pytest.approx(-0.3)
    assert cmp_res["metrics"]["correctness"]["p_value_holm"] is not None

    # Matrix validator rejects mixed thinking modes and mixed builds.
    cell_a = {**rep_5, "cell_id": "a", "condition": "closed_book", "build": "b1", "thinking": "on"}
    with pytest.raises(ValueError, match="thinking-on and thinking-off"):
        validate_single_protocol_matrix([cell_a, {**cell_a, "cell_id": "b", "thinking": "off"}])
    with pytest.raises(ValueError, match="different release builds"):
        validate_single_protocol_matrix([cell_a, {**cell_a, "cell_id": "b", "build": "b2"}])
    with pytest.raises(ValueError, match="diagnostic thinking-off"):
        validate_single_protocol_matrix([{**cell_a, "allow_diagnostic_thinking_off": True}])


def test_tinker_off_fingerprint_glm53_low_recovery_and_top_level_reasoning_tokens():
    """Verify Tinker off fingerprint, GLM-5.3/Kimi 'low' recovery, and top-level usage."""
    from harness145 import backend
    from harness145.thinking_integrity import detect_thinking_leak

    # 1. Top-level usage['reasoning_tokens'] (Modal SGLang format) is detected as a leak.
    leak_top = detect_thinking_leak(
        {
            "choices": [{"finish_reason": "stop", "message": {"content": "391"}}],
            "usage": {"prompt_tokens": 23, "completion_tokens": 30, "reasoning_tokens": 27},
        }
    )
    assert leak_top is not None
    assert "usage_reasoning_tokens_positive" in leak_top["reasons"]
    assert leak_top["reasoning_tokens"] == 27

    # 2. Tinker /chat/completions accepts deepseekv4_1 on thinking and deepseekv4_1_disable_thinking
    #    on submission_recovery.
    async def run_tinker_fp():
        seen = []

        def handler(request):
            body = json.loads(request.content.decode())
            seen.append(body)
            thinking_on = body.get("chat_template_kwargs", {}).get("thinking", True)
            fp = "deepseekv4_1" if thinking_on else "deepseekv4_1_disable_thinking"
            return httpx.Response(
                200,
                json={
                    "model": "base",
                    "system_fingerprint": fp,
                    "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
                },
            )

        tinker_run = SimpleNamespace(
            model_name="dpo-base",
            thinking="on",
            harness="notebook",
            actor=SimpleNamespace(
                kind="custom",
                model="base",
                connection=lambda: SimpleNamespace(
                    model="base",
                    base_url="https://modal-labs-bok--harness-study-tinker-tinker-api.modal.run/v1",
                    headers={"Authorization": "Bearer x"},
                ),
            ),
            backend=SimpleNamespace(
                model="base",
                revision=None,
                reasoning_wire="thinking",
                context_tokens=65536,
                supports_json_mode=False,
            ),
            budget=SimpleNamespace(context_tokens=65536, output_tokens=4096),
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            chat = backend.Chat(tinker_run, client)
            r1 = await chat.generate(
                {
                    "model": "base",
                    "max_tokens": 512,
                    "messages": [{"role": "user", "content": "hi"}],
                    "thinking_mode": "thinking",
                },
                "t1",
            )
            r2 = await chat.generate(
                {
                    "model": "base",
                    "max_tokens": 512,
                    "messages": [{"role": "user", "content": "hi"}],
                    "thinking_mode": "submission_recovery",
                },
                "t2",
            )
        assert r1["system_fingerprint"] == "deepseekv4_1"
        assert r2["system_fingerprint"] == "deepseekv4_1_disable_thinking"
        assert seen[0]["chat_template_kwargs"] == {"thinking": True}
        assert seen[1]["chat_template_kwargs"] == {"thinking": False}

    asyncio.run(run_tinker_fp())

    # 3. GLM-5.3 submission_recovery uses reasoning_effort='low' (while strict 'off' stays 'none').
    body_rec = {}
    backend.apply_reasoning_wire(
        body_rec, "reasoning_effort", thinking_mode="submission_recovery", recovery_effort="low"
    )
    assert body_rec == {"reasoning_effort": "low"}
    body_off = {}
    backend.apply_reasoning_wire(
        body_off, "reasoning_effort", thinking_mode="off", recovery_effort="low"
    )
    assert body_off == {"reasoning_effort": "none"}
