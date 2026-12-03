import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from harness1016 import (
    backend,
    evaluation,
    manage,
    native,
    notebook,
    runner,
    submission_phase,
    workspace,
)
from harness1016.config import PROTOCOL_VERSION, Params, actor_target, default_output_tokens
from harness1016.context import (
    TOOL_HISTORY_BYTES,
    TOOL_RESULT_BYTES,
    ContextLimitError,
    fit_exact_request,
    prepare_request,
)
from harness1016.reliability import (
    audit,
    classify_missing_answer,
    pilot_keys_v1,
    plan_keys,
    render_markdown_table,
    validate_single_protocol_matrix,
)

from standard_eval.dataset import case_for


def test_archive_history_keeps_latest_calls_and_original_request():
    request = {
        "messages": [
            {"role": "user", "content": "question"},
            *[
                {"role": "tool", "tool_call_id": str(index), "content": "汉" * 3000}
                for index in range(6)
            ],
        ],
    }
    compact, policy = prepare_request(
        request, requests_left=8, tools_left=12, archive=True, model_turn=8
    )
    tools = [m for m in compact["messages"] if m["role"] == "tool"]
    assert [msg["tool_call_id"] for msg in tools] == [str(i) for i in range(6)]
    assert len(tools[0]["content"]) == 0
    assert all(len(msg["content"].encode()) <= TOOL_RESULT_BYTES for msg in tools)
    assert sum(len(msg["content"].encode()) for msg in tools) <= TOOL_HISTORY_BYTES
    assert tools[-1]["content"].endswith("汉")
    assert request["messages"][-1]["content"] == "汉" * 3000
    assert policy["shortened_tool_results"] == 6
    assert not policy["save_reminder"]
    assert not policy["early_draft"]

    early, early_policy = prepare_request(
        request, requests_left=20, tools_left=28, archive=True, model_turn=3
    )
    assert early_policy["early_draft"]
    assert "answer.json" in early["messages"][0]["content"]

    warned, warn_policy = prepare_request(
        request, requests_left=5, tools_left=12, archive=True, model_turn=20
    )
    assert warn_policy["save_reminder"] and warn_policy["submission_phase"]
    assert "/work/answer.json" in warned["messages"][-1]["content"]

    closed, closed_policy = prepare_request(
        request, requests_left=24, tools_left=32, archive=False, model_turn=1
    )
    assert closed == request
    assert not closed_policy["save_reminder"]
    assert not closed_policy["early_draft"]


def test_exact_fit_and_multistage_compaction_keep_required_prompt():
    request = {
        "max_tokens": 20,
        "messages": [
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "question"},
            {
                "role": "assistant",
                "content": "old prose " * 15,
                "reasoning_content": "a" * 70,
                "tool_calls": [{"id": "call"}],
            },
            {"role": "tool", "content": "b" * 100, "tool_call_id": "call"},
            {"role": "assistant", "reasoning_content": "new", "content": "recent"},
            {"role": "tool", "content": "new evidence", "tool_call_id": "call2"},
        ],
        "seed": 123,
    }

    def encode(body):
        return {
            "token_ids": [
                ord(character)
                for message in body["messages"]
                for field in ("content", "reasoning_content")
                for character in message.get(field, "")
            ]
        }

    prompt, compact, trace = fit_exact_request(request, 120, encode)
    assert len(prompt["token_ids"]) + request["max_tokens"] <= 120
    assert compact["messages"][:2] == request["messages"][:2]
    assert compact["messages"][2]["tool_calls"] == request["messages"][2]["tool_calls"]
    assert compact["seed"] == request["seed"]
    assert trace["evicted_history"]
    assert request["messages"][2]["reasoning_content"] == "a" * 70

    # Even under tight context, latest tool/reasoning compact cleanly without growing.
    prompt_tight, compact_tight, _ = fit_exact_request(request, 95, encode)
    assert len(prompt_tight["token_ids"]) + request["max_tokens"] <= 95
    assert compact_tight["messages"][:2] == request["messages"][:2]

    with pytest.raises(ContextLimitError) as error:
        fit_exact_request(request, 30, encode)
    assert error.value.budget["output_tokens"] == 20


def test_backend_counts_tokens_compacts_before_http_and_blocks_impossible_requests():
    seen_bodies = []

    def handler(req):
        payload = json.loads(req.content)
        seen_bodies.append(payload)
        return httpx.Response(
            200,
            json={
                "model": "fixture",
                "choices": [{"message": {"content": "ok", "tool_calls": None}}],
                "usage": {"prompt_tokens": 1200, "completion_tokens": 10, "total_tokens": 1210},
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
            {"role": "assistant", "reasoning_content": "思" * 1500, "content": "step1"},
            {"role": "tool", "tool_call_id": "c1", "content": "档" * 1500},
            {"role": "assistant", "content": "step2"},
            {"role": "tool", "tool_call_id": "c2", "content": "short"},
        ],
    }

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            chat = backend.Chat(run, client)
            completed = await chat.generate(large_request, "req-1")
            impossible = {
                "model": "fixture",
                "max_tokens": 2048,
                "messages": [{"role": "user", "content": "文" * 3000}],
            }
            with pytest.raises(ContextLimitError):
                await chat.generate(impossible, "req-2")
            return completed

    completed = asyncio.run(go())
    # Impossible request was blocked locally without sending a second HTTP request.
    assert len(seen_bodies) == 1
    assert completed["matrix_transport"]["history_fit"]["evicted_history"]
    assert completed["matrix_transport"]["prompt_tokens"] == 1200


def test_missing_usage_preserves_successful_provider_payload():
    response = {
        "model": "fixture",
        "choices": [{"message": {"content": "candidate", "tool_calls": None}}],
    }
    device = SimpleNamespace(model="fixture", base_url="https://example.test/v1", headers={})
    run = SimpleNamespace(
        actor=SimpleNamespace(connection=lambda: device, kind="flash-endpoint"),
        harness="dsh_minimal",
        model_name="deepseek",
        backend=SimpleNamespace(
            model="fixture", reasoning_wire="deepseek", supports_json_mode=False
        ),
        budget=SimpleNamespace(context_tokens=131072),
    )

    async def go():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=response))
        ) as client:
            return await backend.Chat(run, client).generate(
                {"model": "fixture", "messages": [], "max_tokens": 4096}, "fixture-id"
            )

    completed = asyncio.run(go())
    assert completed["matrix_transport"]["usage_status"] == "missing_or_invalid"
    assert native.native_completion(completed)["choices"][0]["message"]["tool_calls"] == []
    assert completed["choices"][0]["message"]["tool_calls"] is None


def test_output_token_reservation_defaults_and_piloting():
    assert default_output_tokens("dpo-final", "codex") == 8192
    assert default_output_tokens("dpo-final", "dsh_minimal") == 8192
    assert default_output_tokens("dpo-base", "codex") == 16384
    assert default_output_tokens("deepseek", "codex") == 16384
    assert default_output_tokens("dpo-final", "notebook") == 4096

    p_default = Params(
        model_name="dpo-final",
        actor=actor_target("dpo-final"),
        harness="codex",
        condition="search",
    )
    assert p_default.budget.context_tokens == 32768
    assert p_default.budget.output_tokens == 8192
    assert p_default.prompt_variant == "scoped"
    assert p_default.protocol_version == PROTOCOL_VERSION

    p_pilot = Params(
        model_name="dpo-final",
        actor=actor_target("dpo-final"),
        harness="dsh_minimal",
        condition="search",
        prompt_variant="original",
        output_tokens=4096,
    )
    assert p_pilot.budget.output_tokens == 4096
    assert p_pilot.prompt_variant == "original"
    assert p_pilot.intervention != p_default.intervention

    # Native sampling validator permits piloting smaller output cap even if actor sends 16384.
    overrides = native.validate_native_sampling(
        {"temperature": 0.6, "top_p": 0.95, "max_tokens": 16384}, output_tokens=8192
    )
    assert overrides == {"max_tokens": {"native_requested": 16384, "effective": 8192}}
    with pytest.raises(ValueError, match="Native sampling differs"):
        native.validate_native_sampling({"max_tokens": 12000}, output_tokens=8192)


def test_shared_user_task_wording_and_distinct_original_vs_scoped(tmp_path):
    ws_scoped = tmp_path / "scoped"
    (ws_scoped / "public").mkdir(parents=True)
    (ws_scoped / "public/TASK.md").write_text("# 问题\n\n测试问题\n\n# 范围\n\n范围说明\n")
    # Notebook and native harnesses share exact user-level task wording.
    assert runner.initial_user_content(ws_scoped, "search") == workspace.user_task_content(
        ws_scoped, "search"
    )
    assert runner.initial_user_content(ws_scoped, "closed_book") == workspace.user_task_content(
        ws_scoped, "closed_book"
    )
    assert "/work/answer.json" in workspace.user_task_content(ws_scoped, "search")

    orig_search = workspace.original_task_text("测试原问题？", "search")
    orig_closed = workspace.original_task_text("测试原问题？", "closed_book")
    for text in (orig_search, orig_closed):
        assert "测试原问题？" in text
        assert "# 范围" not in text
        assert "历史资料截止日期" not in text
        assert "上述范围" not in text

    # Original episodes bind to reference_public_input_sha256 without mutating capture.
    ep = {
        "prompt_variant": "original",
        "public_input_sha256": "orig_hash",
        "reference_public_input_sha256": "scoped_ref_hash",
        "submission": {"answer": "ok", "citations": []},
    }
    bound = evaluation.grading_record(ep)
    assert bound["public_input_sha256"] == "scoped_ref_hash"
    assert bound["actor_public_input_sha256"] == "orig_hash"
    assert ep["public_input_sha256"] == "orig_hash"


def test_submission_phase_validates_citations_recovers_length_and_avoids_consecutive_users(
    tmp_path,
):
    catalog = tmp_path / "catalog.jsonl"
    catalog.write_text(
        json.dumps({"document_id": "doc-1", "passage_ids": ["p000001", "p000002"]}) + "\n"
    )
    visible = submission_phase.visible_citations(catalog)

    # Shortened passage ID gets canonical suggestion.
    with pytest.raises(submission_phase.SubmissionValidationError, match="p000001"):
        submission_phase.validate_payload(
            json.dumps(
                {
                    "answer": "事实A发生了。",
                    "citations": [{"claim": "事实A", "document_id": "doc-1", "passage_id": "p1"}],
                },
                ensure_ascii=False,
            ),
            visible,
        )

    # Nonliteral claim identifies index.
    with pytest.raises(
        submission_phase.SubmissionValidationError, match="Nonliteral citation indices: 0"
    ):
        submission_phase.validate_payload(
            json.dumps(
                {
                    "answer": "事实A发生了。",
                    "citations": [
                        {"claim": "改写后的事实", "document_id": "doc-1", "passage_id": "p000001"}
                    ],
                },
                ensure_ascii=False,
            ),
            visible,
        )

    # Fenced JSON is accepted without modifying inner JSON bytes.
    raw_json = (
        '{"answer":"事实A发生了。",'
        '"citations":[{"claim":"事实A","document_id":"doc-1","passage_id":"p000001"}]}'
    )
    payload, parsed, _ = submission_phase.validate_payload(
        f"```json\n{raw_json}\n```", visible, allow_fence=True
    )
    assert payload == raw_json.encode("utf-8")
    assert parsed["answer"] == "事实A发生了。"

    # When source ends in a user message and prior_final is empty, submission_request avoids
    # creating two consecutive user messages.
    req = submission_phase.submission_request(
        {
            "model": "m",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "question"},
            ],
        },
        condition="closed_book",
        seed=1,
        output_tokens=8192,
        prior_final="",
        feedback="hit output limit",
        supports_json_mode=False,
    )
    roles = [m["role"] for m in req["messages"]]
    assert roles == ["system", "user"]
    assert "hit output limit" in req["messages"][-1]["content"]
    assert "response_format" not in req

    # End-to-end reserved submission recovery: attempt 1 hits length, attempt 2 uses p1,
    # attempt 3 succeeds with uncited fallback on final retry.
    (tmp_path / "public").mkdir()
    (tmp_path / "public/catalog.jsonl").write_text(catalog.read_text())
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
                                        "answer": "事实A发生了。",
                                        "citations": [
                                            {
                                                "claim": "事实A",
                                                "document_id": "doc-1",
                                                "passage_id": "p1",
                                            }
                                        ],
                                    },
                                    ensure_ascii=False,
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
                                    "answer": "事实A发生了，但此处未附具体段落引用。",
                                    "citations": [],
                                },
                                ensure_ascii=False,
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
            initial_feedback="no file yet",
            workspace=tmp_path,
            folder=tmp_path / "run",
            seed=42,
            generation_id="gen-1",
            research_requests=21,
            started=0.0 if False else __import__("time").monotonic(),
            responses=responses,
        )
    )
    assert payload_out is not None
    assert phase["accepted"] is True
    assert len(phase["attempts"]) == 3
    assert "p000001" in phase["attempts"][1]["feedback"]
    assert "empty list ([])" in calls[2]["messages"][-1]["content"]


def test_notebook_cross_model_tool_normalization_and_cjk_ranking():
    # Inkling {"name": "bash", "args": {"command": ...}} (the 24,388-rejection bug!)
    canon, meta = notebook.normalize_native_tool_call(
        '{"name": "bash", "args": {"command": "ls /archive"}}'
    )
    assert meta["format"] == "json_name_args_bash"
    assert json.loads(canon)["tool_calls"][0]["arguments"]["command"] == "ls /archive"

    # Inkling fenced JSON
    canon2, meta2 = notebook.normalize_native_tool_call(
        '```json\n{"name": "bash", "args": {"command": "rg 关键词 /archive"}}\n```'
    )
    assert meta2["format"] == "json_name_args_bash"
    assert json.loads(canon2)["tool_calls"][0]["arguments"]["command"] == "rg 关键词 /archive"

    # Qwen/Arete XML tool call
    canon3, meta3 = notebook.normalize_native_tool_call(
        "<tool_call><function=bash><parameter=command>"
        "cat /archive/TASK.md"
        "</parameter></function></tool_call>"
    )
    assert meta3["format"] == "chat_template_tool_call"
    assert json.loads(canon3)["tool_calls"][0]["arguments"]["command"] == "cat /archive/TASK.md"

    # Kimi native tool call
    kimi_msg = (
        '<|open|>tools<|sep|><|open|>call tool="bash" index="1"<|sep|>'
        '<|open|>argument key="command" type="string"<|sep|>ls /archive'
        "<|close|>argument<|sep|><|close|>call<|sep|>"
        "<|close|>tools<|sep|><|close|>message<|sep|>"
    )
    canon4, meta4 = notebook.normalize_native_tool_call(kimi_msg)
    assert meta4["format"] == "kimi_native_tool_call"
    assert json.loads(canon4)["tool_calls"][0]["arguments"]["command"] == "ls /archive"

    # Structured OpenAI tool_calls
    canon5, meta5 = notebook.normalize_structured_tool_calls(
        {
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "arguments": '{"command": "head -n 5 /archive/catalog.jsonl"}',
                    },
                }
            ],
        }
    )
    assert meta5["format"] == "structured_tool_calls"
    assert "head -n 5" in json.loads(canon5)["tool_calls"][0]["arguments"]["command"]

    # Plain prose is never turned into a command.
    raw_prose, meta_none = notebook.normalize_native_tool_call("I should check ls /archive.")
    assert meta_none is None and raw_prose == "I should check ls /archive."

    # Chinese query terms rank the matching archive passage first.
    history = [
        {
            "role": "user",
            "content": (
                "# 问题\n\n《生成式人工智能服务管理暂行办法》规范哪些主体？\n\n# 说明\n\n..."
            ),
        },
        {"role": "assistant", "content": "cmd1"},
        {
            "role": "tool",
            "content": json.dumps(
                {
                    "output": (
                        "Document ID: doc-irrelevant\n[p000001]\n"
                        "这是一段关于天气预报的无关文字。\n\n"
                        "Document ID: doc-relevant\n[p000002]\n"
                        "《生成式人工智能服务管理暂行办法》规范生成式人工智能服务提供者。\n"
                    ),
                    "returncode": 0,
                },
                ensure_ascii=False,
            ),
        },
    ]
    book = notebook.build_research_notebook(history)
    assert len(book["observed_source_excerpts"]) == 2
    assert book["observed_source_excerpts"][0]["document_id"] == "doc-relevant"


def test_notebook_shell_chat_step_handles_inkling_tool_and_catalog_validation(tmp_path):
    from agentic_history.schemas import AgentConfig

    catalog = tmp_path / "catalog.jsonl"
    catalog.write_text(json.dumps({"document_id": "doc-1", "passage_ids": ["p000001"]}) + "\n")
    visible = submission_phase.visible_citations(catalog)
    replies = [
        # Turn 1: Inkling {"name":"bash","args":{"command":...}}
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": '{"name": "bash", "args": {"command": "ls /archive"}}'},
                }
            ]
        },
        # Turn 2: Submission with non-canonical passage_id p1 -> must be rejected with feedback!
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {
                                "answer": "事实A发生了。",
                                "citations": [
                                    {"claim": "事实A", "document_id": "doc-1", "passage_id": "p1"}
                                ],
                            },
                            ensure_ascii=False,
                        )
                    },
                }
            ]
        },
        # Turn 3: Submission with canonical p000001 -> accepted!
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {
                                "answer": "事实A发生了。",
                                "citations": [
                                    {
                                        "claim": "事实A",
                                        "document_id": "doc-1",
                                        "passage_id": "p000001",
                                    }
                                ],
                            },
                            ensure_ascii=False,
                        )
                    },
                }
            ]
        },
    ]

    class FakeBackend:
        def __init__(self):
            self.i = 0

        async def generate(self, body, request_id):
            out = replies[self.i]
            self.i += 1
            return out

    cfg = AgentConfig(
        model="inkling",
        api="chat",
        max_turns=24,
        max_tool_calls=32,
        max_output_tokens=4096,
        timeout_seconds=60,
        extra={"seed": 7},
    )
    chat = notebook.ShellChat(cfg, FakeBackend(), "op-1", condition="search", visible=visible)
    history = [{"role": "user", "content": "# 问题\n\n测试\n"}]

    async def run_steps():
        s1 = await chat.step("system", history, [])
        assert not s1["protocol_feedback"]
        assert s1["tool_calls"][0]["name"] == "bash"
        assert json.loads(s1["tool_calls"][0]["arguments_text"]) == {"command": "ls /archive"}

        s2 = await chat.step("system", history, [])
        assert s2["protocol_feedback"]
        assert not s2["submission_requested"]
        assert "p000001" in s2["tool_calls"][0]["arguments_text"]

        s3 = await chat.step("system", history, [])
        assert not s3["protocol_feedback"]
        assert s3["submission_requested"]
        assert s3["text"] == "事实A发生了。"

    asyncio.run(run_steps())

    # When only 1 shell call remains, turn_prompt enters submit phase with final_turn fallback.
    nearly_done_history = [
        {"role": "user", "content": "# 问题\n\n测试\n"},
        *[{"role": "tool", "content": "{}"} for _ in range(31)],
    ]
    _, prompt_text, ctx_info = notebook.turn_prompt(
        cfg, 10, "system", nearly_done_history, [], 16_384, condition="search"
    )
    assert ctx_info["phase"] == "submit"
    assert "citations: []" in prompt_text


def test_context_failure_classification_does_not_merge_usage_or_http():
    assert (
        native.termination_cause(
            "failed",
            {"type": "ValueError", "message": "context limit or missing usage"},
            None,
            {},
            [],
        )
        == "controller_error"
    )
    err = native.error_details(ContextLimitError(20_000, 8_192, 32_768))
    assert native.termination_cause("failed", err, None, {}, []) == "context_token_limit"
    assert (
        native.termination_cause(
            "failed", {"type": "HTTPStatusError", "http_status": 502}, None, {}, []
        )
        == "http_502"
    )
    assert (
        classify_missing_answer({"termination_cause": "context_token_limit"}, "succeeded")
        == "context"
    )
    assert (
        classify_missing_answer({"termination_cause": "model_request_budget"}, "succeeded")
        == "budget"
    )
    assert (
        classify_missing_answer({"termination_cause": "native_output_token_limit"}, "succeeded")
        == "budget"
    )
    assert (
        classify_missing_answer({"termination_cause": "invalid_submission"}, "succeeded")
        == "invalid_submission"
    )
    assert (
        classify_missing_answer(
            {"termination_cause": "native_submission_reserved", "submission_status": "invalid"},
            "succeeded",
        )
        == "invalid_submission"
    )
    assert (
        classify_missing_answer({"termination_cause": "http_502"}, "succeeded") == "infrastructure"
    )
    assert classify_missing_answer(None, "unreported_trial") == "infrastructure"


def test_valid_file_only_scores_and_full_diagnostics_stay_in_artifacts(monkeypatch):
    from agentic_documents import flash_config

    qid = plan_keys("pilot")[0]
    monkeypatch.setattr(
        flash_config,
        "frozen_dataset",
        lambda: SimpleNamespace(questions=[SimpleNamespace(id=qid, prompts={"zh": "example"})]),
    )
    config_obj = SimpleNamespace(
        condition="closed_book",
        language="zh",
        agent=SimpleNamespace(model="m"),
        judge=SimpleNamespace(provider="glm", model="j"),
    )
    episode = {
        "question_id": qid,
        "generation_id": "g",
        "runtime_sha256": "v",
        "protocol_version": PROTOCOL_VERSION,
        "prompt_variant": "scoped",
        "condition": "closed_book",
        "status": "budget_exhausted",
        "final_answer": "unsubmitted prose",
        "submission_status": "invalid",
        "submission": None,
        "environment": {"termination_cause": "tool_call_budget"},
    }
    trial = {"seed": 1, "seed_sent": True, "trial_index": 0}
    grade = {
        "assessments": {
            "refusal": {"status": "accepted", "assessment": {"score": 0.0}},
            "avoidance": {"status": "accepted", "assessment": {"score": 0.0}},
            "correctness": {"status": "accepted", "assessment": {"score": 0.9}},
            "completeness": {
                "status": "accepted",
                "assessment": {"score": 0.75, "details": "汉" * 8000},
            },
        },
    }
    invalid = evaluation.combine(config_obj, episode, grade, trial, True)
    assert invalid["completeness"] is None
    assert invalid["completeness_covered"] == 0
    assert invalid["correct_valid_answer"] == 0.0
    assert invalid["all_four_rubrics_complete"] == 0.0
    assert invalid["missing_answer_category"] == "budget"
    assert invalid["no_valid_file_count"] == 4
    assert invalid["failed_count"] == 0
    assert invalid["rollouts"][0]["response"] is None

    episode.update(submission_status="valid", submission={"answer": "汉" * 8000})
    scored = evaluation.combine(config_obj, episode, grade, trial, True)
    assert scored["valid_answer"] == 1 and scored["completed_valid_answer"] == 0
    assert scored["completeness"] == 0.75 and scored["completeness_covered"] == 1
    assert scored["correct_valid_answer"] == 0.9
    assert scored["all_four_rubrics_complete"] == 1.0
    assert scored["missing_answer_category"] is None
    assert scored["termination_cause"] == "tool_call_budget"
    assert len(scored["rollouts"][0]["response"].encode()) < 3200
    row = next(item for item in scored["judgments"] if item["rubric"] == "completeness")
    assert json.loads(row["assessment_json"])["full_assessment"] == "grading.json"
    assert len(episode["submission"]["answer"]) == 8000


def pilot_tasks(
    keys, *, protocol_version=PROTOCOL_VERSION, prompt_variant="scoped", output_tokens=8192
):
    return [
        {
            "task_key": key,
            "trials": [
                {
                    "trial_index": index,
                    "status": "succeeded",
                    "result": {
                        "trial_index": index,
                        "seed": case_for(key, index)["seed"],
                        "seed_sent": True,
                        "valid_answer": 1,
                        "completed_valid_answer": 1,
                        "refusal": 0.0,
                        "avoidance": 0.0,
                        "correctness": 0.9,
                        "completeness": 1.0,
                        "expected_judgments": 4,
                        "completed_count": 4,
                        "scored_count": 4,
                        "failed_count": 0,
                        "unscorable_count": 0,
                        "judge_refused_count": 0,
                        "termination_cause": "completed",
                        "submission_status": "valid",
                        "generation_status": "completed",
                        "generation_id": f"gen-{key}-{index}",
                        "runtime_build": "test",
                        "protocol_version": protocol_version,
                        "prompt_variant": prompt_variant,
                        "output_tokens": output_tokens,
                    },
                }
                for index in range(2)
            ],
        }
        for key in keys
    ]


def test_pilot_95_90_gate_missing_categories_and_correct_per_planned():
    keys = plan_keys("pilot", pilot_version="v2")
    assert set(
        pilot_keys_v1(
            set(plan_keys("pilot", pilot_version="v1"))
            | set(plan_keys("remaining", pilot_version="v1"))
        )
    ).isdisjoint(keys)
    tasks = pilot_tasks(keys)
    ok_report = audit(tasks, keys, expected_protocol_version=PROTOCOL_VERSION)
    assert ok_report["meets_delivery_and_grading_gate"]
    assert ok_report["valid_answer_rate"] == 1.0
    assert ok_report["complete_rubric_records_among_valid_rate"] == 1.0
    assert pytest.approx(ok_report["correct_valid_answers_per_planned_trial"]) == 0.9
    assert sum(ok_report["missing_answer_failures"].values()) == 0

    # 60/64 valid (93.75%) MUST FAIL the 95% valid-answer gate.
    below_95 = pilot_tasks(keys)
    for idx, cause in enumerate(
        ("model_request_budget", "invalid_submission", "http_502", "context_token_limit")
    ):
        below_95[idx]["trials"][0]["result"].update(
            valid_answer=0,
            completed_valid_answer=0,
            refusal=None,
            avoidance=None,
            correctness=None,
            completeness=None,
            termination_cause=cause,
            submission_status="invalid" if cause == "invalid_submission" else "missing",
        )
    rep_93 = audit(below_95, keys, expected_protocol_version=PROTOCOL_VERSION)
    assert rep_93["valid_answers"] == 60
    assert not rep_93["meets_delivery_and_grading_gate"]
    assert rep_93["missing_answer_failures"] == {
        "context": 1,
        "budget": 1,
        "invalid_submission": 1,
        "infrastructure": 1,
    }
    assert sum(rep_93["missing_answer_failures"].values()) == 4

    # 64/64 valid but only 57/64 complete 4-rubric records (89.1%) MUST FAIL the 90% rubric gate.
    below_90 = pilot_tasks(keys)
    for idx in range(7):
        below_90[idx]["trials"][0]["result"].update(
            correctness=None,
            scored_count=3,
            completed_count=3,
            failed_count=1,
        )
    rep_89 = audit(below_90, keys, expected_protocol_version=PROTOCOL_VERSION)
    assert rep_89["valid_answers"] == 64
    assert rep_89["complete_rubric_records_among_valid"] == 57
    assert rep_89["judge_failures"]["regrade_eligible_trials"] == 7
    assert len(rep_89["judge_failures"]["regrade_eligible_tasks"]) == 7
    assert not rep_89["meets_delivery_and_grading_gate"]

    # Survivor-only 1/64 valid has conditional mean 0.9 but end-to-end correct/planned = 0.9/64.
    survivor = pilot_tasks(keys)
    for task in survivor[1:]:
        for trial in task["trials"]:
            trial["result"].update(
                valid_answer=0,
                completed_valid_answer=0,
                refusal=None,
                avoidance=None,
                correctness=None,
                completeness=None,
                termination_cause="context_token_limit",
            )
    survivor[0]["trials"].pop()
    rep_surv = audit(survivor, keys, expected_protocol_version=PROTOCOL_VERSION)
    assert rep_surv["valid_answers"] == 1
    assert rep_surv["metrics"]["correctness"]["graded_file_mean"] == 0.9
    assert pytest.approx(rep_surv["correct_valid_answers_per_planned_trial"]) == 0.9 / 64
    assert rep_surv["missing_answer_failures"]["context"] == 62
    assert rep_surv["missing_answer_failures"]["infrastructure"] == 1
    assert not rep_surv["meets_delivery_and_grading_gate"]
    with pytest.raises(ValueError, match="duplicate"):
        audit(survivor + survivor, keys)


def test_matrix_refuses_mixed_protocols_prompt_variants_or_historical_cells():
    keys = plan_keys("pilot", pilot_version="v2")
    cell_a = {
        **audit(
            pilot_tasks(keys, prompt_variant="scoped"),
            keys,
            expected_protocol_version=PROTOCOL_VERSION,
        ),
        "cell_id": "deepseek-codex-search",
        "prompt_variant": "scoped",
    }
    cell_b = {
        **audit(
            pilot_tasks(keys, prompt_variant="original"),
            keys,
            expected_protocol_version=PROTOCOL_VERSION,
        ),
        "cell_id": "deepseek-codex-search-original",
        "prompt_variant": "original",
    }
    md = render_markdown_table([cell_a], expected_protocol_version=PROTOCOL_VERSION)
    assert "Fully correct (1.0) / planned" in md
    assert "Expected correctness / planned" in md
    assert "Missing (ctx / bud / inv / infra)" in md

    with pytest.raises(ValueError, match="original and scoped"):
        validate_single_protocol_matrix([cell_a, cell_b])
    with pytest.raises(ValueError, match="protocol_version"):
        validate_single_protocol_matrix([{**cell_a, "protocol_version": "matched1016-reliable-v1"}])
    with pytest.raises(ValueError, match="historical low-delivery"):
        validate_single_protocol_matrix([{**cell_a, "historical_low_delivery": True}])


def test_judge_transient_retry_and_saved_answer_only_regrade(tmp_path, monkeypatch):
    attempts = 0

    def handler(req):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(503, json={"error": "overloaded"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await evaluation._post_judge_with_retry(
                client,
                "https://judge.test/v1/chat/completions",
                headers={},
                json_body={"model": "glm"},
                raise_if_cancelled=lambda: None,
                max_retries=3,
                base_delay=0.001,
            )

    reply = asyncio.run(go())
    assert reply.status_code == 200 and attempts == 3

    # Regrade verifies byte-identical saved generation fields and only replaces failed trials.
    keys = plan_keys("pilot", pilot_version="v2")
    src_tasks = pilot_tasks(keys)
    # Trial 1 of task 0 had a judge failure; trial 0 was already complete with correctness=0.9.
    src_tasks[0]["trials"][1]["result"].update(
        correctness=None, scored_count=3, completed_count=3, failed_count=1
    )
    reg_tasks = [json.loads(json.dumps(src_tasks[0]))]
    # Regrade recovers trial 1 AND produces a different score on trial 0 (must not overwrite!).
    reg_tasks[0]["trials"][0]["result"]["correctness"] = 0.5
    reg_tasks[0]["trials"][1]["result"].update(
        correctness=0.8, scored_count=4, completed_count=4, failed_count=0
    )
    source_export = {"job": {"job_id": "jb-src", "status": "succeeded"}, "tasks": src_tasks}
    regrade_export = {
        "job": {"job_id": "jb-reg", "solving_job_id": "jb-src", "status": "succeeded"},
        "tasks": reg_tasks,
    }
    summary = manage.verify_regrade(source_export, regrade_export)
    assert summary["verified_saved_generations"] == 2
    assert summary["trials_with_recovered_scores"] == 1

    merged = manage.merge_regrade_export(source_export, regrade_export)
    assert merged["tasks"][0]["trials"][0]["result"]["correctness"] == 0.9  # untouched!
    assert merged["tasks"][0]["trials"][1]["result"]["correctness"] == 0.8  # recovered!

    # Tampering with generation_id in a regrade MUST fail verification.
    tampered = json.loads(json.dumps(regrade_export))
    tampered["tasks"][0]["trials"][1]["result"]["generation_id"] = "regenerated-different-id"
    with pytest.raises(ValueError, match="altered saved generation field 'generation_id'"):
        manage.verify_regrade(source_export, tampered)


def test_scale_up_requires_passing_closed_book_and_archive(tmp_path, monkeypatch):
    scopes = []

    def inspect(root, release, model, harness, condition, stage, **kwargs):
        scopes.append((condition, kwargs["prompt_variant"]))
        return {"passed": condition == "closed_book"}

    def surprise(*args):
        raise AssertionError("submission must be gated")

    monkeypatch.setattr(manage, "inspect_job", inspect)
    monkeypatch.setattr(manage, "flash", surprise)
    with pytest.raises(ValueError, match="search .* pilot did not pass"):
        manage.submit(
            tmp_path,
            {"release_id": "release", "pilot_version": "v2", "protocol_version": PROTOCOL_VERSION},
            "dpo-final",
            "dsh_minimal",
            "search",
            "remaining",
            prompt_variant="original",
        )
    assert scopes == [("closed_book", "original"), ("search", "original")]


def test_flash_definition_compiles_with_delivery_as_primary():
    from modal_evals.publish import load_definition

    definition = load_definition("harness1016.evaluation:evaluation")
    assert definition.key == manage.EVALUATION_KEY
    assert len(evaluation.questions()) == 1016
    tasks = asyncio.run(evaluation.CampaignTasks(stage="pilot").resolve(None))
    assert [task.key for task in tasks] == plan_keys("pilot", pilot_version="v2")


def test_exact_window_replay_with_real_dpo_codec():
    from functools import partial

    from harness1016.protocol import encode_request
    from harness1016.tinker import codec

    encode = partial(encode_request, *codec())
    tools = [{"type": "function", "function": {"name": "shell", "parameters": {"type": "object"}}}]
    request = {
        "max_tokens": 8192,
        "tools": tools,
        "messages": [
            {"role": "user", "content": "查找档案证据并回答原问题。"},
            *[
                message
                for turn in range(4)
                for message in (
                    {
                        "role": "assistant",
                        "reasoning_content": " 查找 更多 档案" * 3600,
                        "tool_calls": [
                            {
                                "id": f"c{turn}",
                                "type": "function",
                                "function": {"name": "shell", "arguments": "{}"},
                            },
                        ],
                    },
                    {"role": "tool", "tool_call_id": f"c{turn}", "content": "保留原文证据" * 1000},
                )
            ],
        ],
    }
    tool_content, _ = prepare_request(request, requests_left=7, tools_left=12, archive=True)
    assert len(encode(tool_content)["token_ids"]) + request["max_tokens"] > 32768
    fitted, compact, trace = fit_exact_request(tool_content, 32768, encode)
    assert len(fitted["token_ids"]) + request["max_tokens"] <= 32768
    assert trace["evicted_history"]
    assert compact["tools"] == tools
    assert compact["messages"][-1] == tool_content["messages"][-1]


def test_gate_rejects_stale_release_or_build():
    model, harness, condition = "dpo-final", "dsh_minimal", "search"
    config_params = manage.params(model, harness, condition)
    keys = plan_keys("pilot", pilot_version="v2")
    export = {
        "job": {
            "release_id": "expected",
            "evaluation_key": manage.EVALUATION_KEY,
            "evaluation_visibility": "EVALUATION_VISIBILITY_PRIVATE",
            "trials_per_task": 2,
            "status": "succeeded",
            "params": config_params,
            "grade_params": {"judge": manage.JUDGE},
            "source": {"stage": "pilot", "pilot_version": "v2"},
        },
        "tasks": pilot_tasks(keys),
    }
    release = {
        "release_id": "expected",
        "build": "test",
        "protocol_version": PROTOCOL_VERSION,
        "pilot_version": "v2",
    }
    assert manage.audit_job(export, release=release, expected_params=config_params, stage="pilot")[
        "passed"
    ]
    with pytest.raises(ValueError, match="different source build"):
        manage.audit_job(
            export,
            release={**release, "build": "old"},
            expected_params=config_params,
            stage="pilot",
        )
    with pytest.raises(ValueError, match="job identity"):
        manage.audit_job(
            export,
            release={**release, "release_id": "old"},
            expected_params=config_params,
            stage="pilot",
        )
    with pytest.raises(ValueError, match="Protocol version mismatch"):
        manage.audit_job(
            export,
            release={**release, "protocol_version": "matched1016-reliable-v1"},
            expected_params=config_params,
            stage="pilot",
        )


def test_manage_regrade_submits_only_failed_tasks_and_matrix_report_writes_files(
    tmp_path, monkeypatch
):
    keys = plan_keys("pilot", pilot_version="v2")
    model, harness, condition = "deepseek", "codex", "search"
    config_params = manage.params(model, harness, condition)
    release = {
        "release_id": "el-test",
        "build": "test",
        "protocol_version": PROTOCOL_VERSION,
        "pilot_version": "v2",
    }
    src_tasks = pilot_tasks(keys, output_tokens=config_params["output_tokens"])
    src_tasks[0]["trials"][1]["result"].update(
        correctness=None, scored_count=3, completed_count=3, failed_count=1
    )
    src_export = {
        "job": {
            "job_id": "jb-src-1",
            "release_id": "el-test",
            "evaluation_key": manage.EVALUATION_KEY,
            "evaluation_visibility": "EVALUATION_VISIBILITY_PRIVATE",
            "trials_per_task": 2,
            "status": "succeeded",
            "params": config_params,
            "grade_params": {"judge": manage.JUDGE},
            "source": {"stage": "pilot", "pilot_version": "v2"},
        },
        "tasks": src_tasks,
    }
    receipt = manage.receipt_path(tmp_path, model, harness, condition, "pilot")
    manage.write(receipt, {"job_id": "jb-src-1"})

    flash_calls = []

    def fake_flash(*args):
        flash_calls.append(args)
        if args[0] == "results" and args[1] == "jb-src-1":
            return src_export
        if args[0] == "regrade":
            return {"job_id": "jb-reg-1", "release_id": "el-test"}
        raise AssertionError(f"Unexpected flash call: {args}")

    monkeypatch.setattr(manage, "flash", fake_flash)
    reg_receipt = manage.regrade(tmp_path, release, model, harness, condition, "pilot")
    assert reg_receipt["job_id"] == "jb-reg-1"
    assert reg_receipt["task_keys"] == [keys[0]]
    regrade_call = next(c for c in flash_calls if c[0] == "regrade")
    assert regrade_call[1] == "jb-src-1"
    assert "--task" in regrade_call and keys[0] in regrade_call
    # Never called `run` (no model regeneration!).
    assert all(c[0] != "run" for c in flash_calls)

    # Now verify matrix_report writes both JSON and Markdown and refuses mixed protocols.
    cell = {
        **audit(pilot_tasks(keys), keys, expected_protocol_version=PROTOCOL_VERSION),
        "cell_id": "deepseek-codex-search",
        "prompt_variant": "scoped",
        "protocol_version": PROTOCOL_VERSION,
    }
    manage.write(tmp_path / "deepseek-codex-search-report.json", cell)
    summary = manage.matrix_report(tmp_path, expected_prompt_variant="scoped")
    assert len(summary["cells"]) == 1
    assert (tmp_path / "matrix-report-scoped.json").is_file()
    md = (tmp_path / "matrix-report-scoped.md").read_text()
    assert "deepseek-codex-search" in md
    assert "Fully correct (1.0) / planned" in md
    assert "Expected correctness / planned" in md


def test_direct_qa_distinct_original_vs_scoped_and_shared_judge_binding(monkeypatch):
    from harness1016 import direct, eligibility

    qid = plan_keys("pilot", pilot_version="v2")[0]
    monkeypatch.setattr(
        direct,
        "contexts",
        lambda: {
            qid: {
                "closed_book": {
                    "task": "# 问题\n\n原题内容\n\n# 范围\n\n范围内容\n\n# 说明\n\n写文件",
                    "public_hash": "ref-closed-hash",
                }
            }
        },
    )
    monkeypatch.setattr(direct, "dataset", lambda: SimpleNamespace(version="v-test"))

    p_orig = Params(
        model_name="qwen",
        actor=actor_target("qwen"),
        harness="direct",
        condition="closed_book",
        prompt_variant="original",
    )
    assert p_orig.budget.output_tokens == 8192

    with pytest.raises(ValueError, match="closed_book"):
        Params(
            model_name="qwen",
            actor=actor_target("qwen"),
            harness="direct",
            condition="search",
        )

    orig_prompt = direct.direct_user_prompt(qid, "original")
    scoped_prompt = direct.direct_user_prompt(qid, "scoped")
    assert "# 范围" not in orig_prompt
    assert "# 范围" in scoped_prompt and "# 说明" not in scoped_prompt

    class FakeDirectBackend:
        def __init__(self, reply):
            self.reply = reply

        async def generate(self, body, request_id):
            return self.reply

    ctx = SimpleNamespace(raise_if_cancelled=lambda: None)
    q = SimpleNamespace(id=qid)

    ep_ok = asyncio.run(
        direct.direct_episode(
            ctx,
            p_orig,
            q,
            0,
            FakeDirectBackend(
                {"choices": [{"finish_reason": "stop", "message": {"content": "直接回答。"}}]}
            ),
        )
    )
    assert eligibility.candidate(ep_ok) == "直接回答。"
    assert ep_ok["delivery"]["valid_file"] is True
    assert ep_ok["delivery"]["completed_valid_file"] is True
    bound = evaluation.grading_record(ep_ok)
    assert bound["public_input_sha256"] == "ref-closed-hash"
    assert bound["actor_public_input_sha256"] == ep_ok["public_input_sha256"]

    # Reasoning-only output-token cutoff produces empty answer classified under budget.
    ep_len = asyncio.run(
        direct.direct_episode(
            ctx,
            p_orig,
            q,
            0,
            FakeDirectBackend(
                {"choices": [{"finish_reason": "length", "message": {"content": ""}}]}
            ),
        )
    )
    assert eligibility.candidate(ep_len) is None
    assert ep_len["delivery"]["valid_file"] is False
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


def test_submission_request_forwards_invalid_draft_for_repair():
    req = submission_phase.submission_request(
        {
            "model": "m",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "q"},
                {"role": "tool", "tool_call_id": "t1", "content": "obs"},
            ],
        },
        condition="search",
        seed=9,
        output_tokens=8192,
        prior_final="",
        prior_draft='{"answer":"draft","citations":[{"claim":"bad","document_id":"d","passage_id":"p1"}]}',
        feedback="Invalid draft citation p1",
    )
    assert any(
        m["role"] == "assistant" and '"answer":"draft"' in m["content"] for m in req["messages"]
    )
    assert req["messages"][-1]["role"] == "user"
    assert "Invalid draft citation p1" in req["messages"][-1]["content"]


def test_independent_submission_output_cap_closed_book_citations_and_cross_tab():
    p = Params(
        model_name="dpo-final",
        actor=actor_target("dpo-final"),
        harness="dsh_minimal",
        condition="search",
        output_tokens=4096,
        submission_output_tokens=8192,
    )
    assert p.budget.output_tokens == 4096
    assert p.budget.submission_output_tokens == 8192
    assert "out4096:sub8192" in p.intervention

    with pytest.raises(submission_phase.SubmissionValidationError, match="closed-book"):
        submission_phase.validate_payload(
            json.dumps(
                {
                    "answer": "事实A。",
                    "citations": [{"claim": "事实A", "document_id": "d", "passage_id": "p000001"}],
                },
                ensure_ascii=False,
            ),
            set(),
            condition="closed_book",
        )

    # Cross-tab delivery x exit cause preserves valid saved drafts that exited on budget.
    keys = plan_keys("pilot", pilot_version="v2")
    tasks = pilot_tasks(keys)
    tasks[0]["trials"][0]["result"].update(
        termination_cause="model_request_budget",
        completed_valid_answer=0,
        executed_shell_commands=5,
        rejected_actions=1,
    )
    tasks[0]["trials"][1]["result"].update(
        valid_answer=0,
        completed_valid_answer=0,
        refusal=None,
        avoidance=None,
        correctness=None,
        completeness=None,
        termination_cause="model_request_budget",
    )
    rep = audit(tasks, keys, expected_protocol_version=PROTOCOL_VERSION)
    assert rep["delivery_by_exit_cause"]["model_request_budget"] == {"valid": 1, "missing": 1}
    assert rep["tool_use_diagnostics"]["trials_with_executed_shell_command"] == 1
    assert rep["tool_use_diagnostics"]["total_executed_shell_commands"] == 5
    assert rep["tool_use_diagnostics"]["total_rejected_actions"] == 1


def test_prepare_request_warned_reminder_never_exceeds_archive_byte_caps():
    request = {
        "messages": [
            {"role": "user", "content": "question"},
            *[{"role": "tool", "tool_call_id": f"c{i}", "content": "汉" * 2000} for i in range(5)],
        ]
    }
    compact, policy = prepare_request(
        request, requests_left=5, tools_left=5, archive=True, model_turn=19
    )
    tools = [m for m in compact["messages"] if m["role"] == "tool"]
    assert policy["save_reminder"] is True
    assert "/work/answer.json" in tools[-1]["content"]
    per_sizes = [len(m["content"].encode("utf-8")) for m in tools]
    assert all(size <= TOOL_RESULT_BYTES for size in per_sizes)
    assert sum(per_sizes) <= TOOL_HISTORY_BYTES
    assert policy["tool_bytes_after"] == sum(per_sizes)


def test_http_preflight_upper_bound_calibration_and_stage8_transaction_eviction():
    from functools import partial

    from harness1016.context import (
        estimate_request_base_tokens,
        estimate_request_tokens,
        fit_request,
    )
    from harness1016.protocol import encode_request
    from harness1016.tinker import codec

    # Verify estimate_request_tokens never undercounts real V4.1 rendered tokens on dense tool JSON.
    encode = partial(encode_request, *codec())
    dense_tool_req = {
        "model": "fixture",
        "max_tokens": 4096,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "shell",
                    "description": "Run shell command",
                    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
                },
            }
        ],
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "查找事实"},
            *[
                msg
                for i in range(6)
                for msg in (
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"call_{i}",
                                "type": "function",
                                "function": {
                                    "name": "shell",
                                    "arguments": json.dumps({"command": f"echo {'a1,' * 80}"}),
                                },
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": f"call_{i}", "content": "ok " * 50},
                )
            ],
        ],
    }
    exact_v41 = len(encode(dense_tool_req)["token_ids"])
    estimated = estimate_request_tokens(dense_tool_req)
    assert estimated >= exact_v41

    # Verify Stage 5 clips multi-byte Chinese even when OMITTED marker increases char count,
    # and Stage 8 atomically evicts completed (assistant + tool) transactions while protecting
    # system + initial user + final transaction.
    stage8_req = {
        "max_tokens": 100,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "initial task"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "old1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": "x" * 600},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "old1", "content": "汉" * 513},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "new1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": '{"command":"ls"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "new1", "content": "latest"},
        ],
    }

    def byte_counter(req):
        return len(json.dumps(req["messages"], ensure_ascii=False).encode("utf-8"))

    compacted, trace = fit_request(stage8_req, 500, byte_counter)
    assert byte_counter(compacted) + 100 <= 500
    assert compacted["messages"][0]["content"] == "sys"
    assert compacted["messages"][1]["content"] == "initial task"
    assert compacted["messages"][-1]["tool_call_id"] == "new1"
    assert compacted["messages"][-2]["tool_calls"][0]["id"] == "new1"
    assert any(ev["action"] == "evict_completed_transaction" for ev in trace["evicted_history"])

    # Verify calibration divides by unpadded base tokens (excluding SAFETY_MARGIN_TOKENS).
    device = SimpleNamespace(model="fixture", base_url="https://example.test/v1", headers={})
    run = SimpleNamespace(
        actor=SimpleNamespace(connection=lambda: device, kind="flash-endpoint"),
        harness="dsh_minimal",
        model_name="deepseek",
        backend=SimpleNamespace(
            model="fixture", reasoning_wire="deepseek", supports_json_mode=False
        ),
        budget=SimpleNamespace(context_tokens=131072),
    )
    probe_req = {
        "model": "fixture",
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": "hello world " * 40}],
    }
    base_est = estimate_request_base_tokens(probe_req)
    reported_prompt = base_est * 2

    def handler(req):
        return httpx.Response(
            200,
            json={
                "model": "fixture",
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": reported_prompt,
                    "completion_tokens": 5,
                    "total_tokens": reported_prompt + 5,
                },
            },
        )

    async def run_cal():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            chat = backend.Chat(run, client)
            await chat.generate(probe_req, "cal-1")
            return chat.calibration_ratio, chat.estimate_tokens(probe_req)

    ratio, next_est = asyncio.run(run_cal())
    assert pytest.approx(ratio, rel=1e-6) == 2.0
    assert next_est >= reported_prompt + 256


def test_length_recovery_across_all_four_wires_arete_systems_retries_and_null_usage():
    from harness1016 import protocol, tinker

    # 1. All 4 reasoning_wire modes translate thinking_mode='length_recovery' cleanly.
    expected_wires = {
        "deepseek": lambda b: (
            b.get("thinking") == {"type": "disabled"} and b.get("reasoning_effort") == "none"
        ),
        "enable_thinking": lambda b: b.get("chat_template_kwargs") == {"enable_thinking": False},
        "thinking": lambda b: b.get("chat_template_kwargs") == {"thinking": False},
        "reasoning_effort": lambda b: b.get("reasoning_effort") == "none",
    }
    for wire, check in expected_wires.items():
        captured = []

        def make_handler(log):
            def handler(req):
                log.append(json.loads(req.content))
                if len(log) == 1:
                    return httpx.Response(503, headers={"Retry-After": "0.001"}, text="overloaded")
                return httpx.Response(
                    200,
                    json={
                        "model": "fixture",
                        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
                    },
                )

            return handler

        device = SimpleNamespace(model="fixture", base_url="https://example.test/v1", headers={})
        run = SimpleNamespace(
            actor=SimpleNamespace(connection=lambda dev=device: dev, kind="flash-endpoint"),
            harness="direct",
            model_name="qwen",
            backend=SimpleNamespace(
                model="fixture", reasoning_wire=wire, supports_json_mode=False, revision="r"
            ),
            budget=SimpleNamespace(context_tokens=131072),
        )

        wire_handler = make_handler(captured)

        async def go(active_run=run, active_handler=wire_handler):
            async with httpx.AsyncClient(transport=httpx.MockTransport(active_handler)) as client:
                return await backend.Chat(active_run, client).generate(
                    {
                        "model": "fixture",
                        "max_tokens": 1024,
                        "thinking_mode": "length_recovery",
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                    "req-wire",
                )

        res = asyncio.run(go())
        assert len(captured) == 2  # Retried 503 once before succeeding
        assert check(captured[-1])
        assert res["matrix_transport"]["thinking_mode"] == "length_recovery"

    # 2. Arete collapses both leading and mid-conversation system messages across all harnesses.
    collapsed = backend.join_leading_system_messages(
        [
            {"role": "system", "content": "sys1"},
            {"role": "system", "content": "sys2"},
            {"role": "user", "content": "q"},
            {"role": "system", "content": "mid-dev"},
            {"role": "assistant", "content": "a"},
        ]
    )
    assert [m["role"] for m in collapsed] == ["system", "user", "assistant"]
    assert collapsed[0]["content"] == "sys1\n\nsys2\n\nmid-dev"

    # 3. Tinker exact codec supports length_recovery ('chat' mode) without thinking tags.
    enc, tok = tinker.codec()
    encoded = protocol.encode_request(
        enc,
        tok,
        {"messages": [{"role": "user", "content": "直接回答"}]},
        thinking_mode="length_recovery",
    )
    assert encoded["template_kwargs"] == {"thinking_mode": "chat"}
    assert encoded["rendered_text"].endswith("</think>")
    decoded, err = protocol.decode_assistant(
        enc, "最终答案。", length_limited=True, thinking_mode="length_recovery"
    )
    assert err is None and decoded["content"] == "最终答案。" and decoded["reasoning_content"] == ""

    # 4. protocol.assistant_items handles tool_calls=None and native_completion supplies safe usage.
    comp_no_usage = {
        "id": "c1",
        "model": "qwen",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "done", "tool_calls": None},
            }
        ],
    }
    items = protocol.assistant_items(comp_no_usage)
    assert len(items) == 1 and items[0]["type"] == "message"
    resp_obj = protocol.response_object(comp_no_usage)
    assert resp_obj["usage"] == {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    forwarded = native.native_completion(comp_no_usage)
    assert forwarded["usage"] == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    assert forwarded["choices"][0]["message"]["tool_calls"] == []
    assert "usage" not in comp_no_usage


def test_direct_qa_length_recovery_rejects_partial_truncation_and_normalizes_blocks(monkeypatch):
    from harness1016 import direct, eligibility

    qid = plan_keys("pilot", pilot_version="v2")[0]
    monkeypatch.setattr(
        direct,
        "contexts",
        lambda: {
            qid: {"closed_book": {"task": "# 问题\n\n原题\n\n# 说明\n\n写文件", "public_hash": "h"}}
        },
    )
    monkeypatch.setattr(direct, "dataset", lambda: SimpleNamespace(version="v-test"))
    run = Params(
        model_name="qwen",
        actor=actor_target("qwen"),
        harness="direct",
        condition="closed_book",
        prompt_variant="original",
    )
    assert run.budget.model_requests == 2 and run.budget.tool_calls == 0
    ctx = SimpleNamespace(raise_if_cancelled=lambda: None)
    q = SimpleNamespace(id=qid)

    # 1. Partial text on finish_reason='length' is NOT graded; turn 2 recovers with length_recovery.
    seen_reqs = []

    class RecoveringBackend:
        async def generate(self, body, request_id):
            seen_reqs.append(body)
            if len(seen_reqs) == 1:
                return {
                    "choices": [{"finish_reason": "length", "message": {"content": "未完成..."}}]
                }
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": [{"type": "text", "text": "完整直接回答。"}]},
                    }
                ]
            }

    ep_rec = asyncio.run(direct.direct_episode(ctx, run, q, 0, RecoveringBackend()))
    assert len(seen_reqs) == 2
    assert seen_reqs[0]["thinking_mode"] == "thinking"
    assert seen_reqs[1]["thinking_mode"] == "length_recovery"
    assert ep_rec["length_recovery"] == {"triggered": True, "attempts": 2, "recovered": True}
    assert eligibility.candidate(ep_rec) == "完整直接回答。"
    assert ep_rec["delivery"]["valid_file"] is True

    # 2. If both turns hit length with partial text, partial text is NEVER graded as valid.
    class AlwaysTruncatedBackend:
        async def generate(self, body, request_id):
            return {"choices": [{"finish_reason": "length", "message": {"content": "半截答案"}}]}

    ep_trunc = asyncio.run(direct.direct_episode(ctx, run, q, 0, AlwaysTruncatedBackend()))
    assert ep_trunc["status"] == "truncated"
    assert ep_trunc["submission_status"] == "truncated"
    assert eligibility.candidate(ep_trunc) is None
    assert ep_trunc["delivery"]["valid_file"] is False
    assert ep_trunc["final_answer"] == "半截答案"

    # 3. Non-stop content_filter with text is also never valid.
    class FilteredBackend:
        async def generate(self, body, request_id):
            return {
                "choices": [{"finish_reason": "content_filter", "message": {"content": "过滤前"}}]
            }

    ep_filt = asyncio.run(direct.direct_episode(ctx, run, q, 0, FilteredBackend()))
    assert eligibility.candidate(ep_filt) is None
    assert ep_filt["delivery"]["valid_file"] is False


def test_submission_phase_whitespace_bytes_roles_and_length_recovery(tmp_path):
    catalog = tmp_path / "catalog.jsonl"
    catalog.write_text(json.dumps({"document_id": "doc-1", "passage_ids": ["p000001"]}) + "\n")
    visible = submission_phase.visible_citations(catalog)

    # Whitespace-only answer and claim are rejected.
    with pytest.raises(submission_phase.SubmissionValidationError, match="non-whitespace"):
        submission_phase.validate_payload('{"answer":"   ","citations":[]}', visible)
    with pytest.raises(submission_phase.SubmissionValidationError, match="non-whitespace"):
        submission_phase.validate_payload(
            '{"answer":"a   b","citations":'
            '[{"claim":"   ","document_id":"doc-1","passage_id":"p000001"}]}',
            visible,
        )

    # Unfenced plain JSON keeps exact surrounding whitespace bytes untouched.
    plain = '  {"answer":"精确字节。","citations":[]} \n'
    payload, _, _ = submission_phase.validate_payload(plain, visible, allow_fence=True)
    assert payload == plain.encode("utf-8")

    # 5,000-digit integer JSON raises SubmissionValidationError (not uncaught ValueError).
    huge_int = '{"answer": ' + ("9" * 5000) + ', "citations": []}'
    with pytest.raises(submission_phase.SubmissionValidationError):
        submission_phase.validate_payload(huge_int, visible, allow_fence=True)

    # Role-boundary & orphan tool_call cleanup: assistant-ending source + prior_draft never creates
    # consecutive assistant messages, and dangling trailing tool_calls are removed.
    req = submission_phase.submission_request(
        {
            "model": "m",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "q"},
                {
                    "role": "assistant",
                    "content": "partial thought",
                    "tool_calls": [
                        {
                            "id": "orphan",
                            "type": "function",
                            "function": {"name": "bash", "arguments": "{}"},
                        }
                    ],
                },
            ],
        },
        condition="search",
        seed=5,
        output_tokens=8192,
        prior_draft='{"answer":"draft answer","citations":[]}',
        feedback="Validation issue",
    )
    assert [m["role"] for m in req["messages"]] == ["system", "user", "assistant", "user"]
    assert "tool_calls" not in req["messages"][2]
    assert "draft answer" in req["messages"][-1]["content"]

    # Wrapped draft citation error triggers drop_citations on final retry AND preserves draft answer
    # AND switches to length_recovery after a length cutoff!
    (tmp_path / "public").mkdir()
    (tmp_path / "public/catalog.jsonl").write_text(catalog.read_text())
    calls = []

    class RecoveryBackend:
        async def generate(self, body, request_id):
            calls.append(body)
            if len(calls) == 1:
                return {"choices": [{"finish_reason": "length", "message": {"content": ""}}]}
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {"answer": "保留研究结论，此处不附具体引用。", "citations": []},
                                ensure_ascii=False,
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
            episode_seconds=2400,
            reserved_submission_requests=2,
        ),
        backend=SimpleNamespace(supports_json_mode=False),
    )
    ctx = SimpleNamespace(raise_if_cancelled=lambda: None)
    payload_out, phase = asyncio.run(
        native.generate_native_submission(
            ctx,
            run,
            RecoveryBackend(),
            source={
                "model": "m",
                "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
            },
            prior_final="",
            prior_draft='{"answer":"保留研究结论","citations":[{"claim":"bad","document_id":"doc-1","passage_id":"p1"}]}',
            initial_feedback=(
                "Your draft /work/answer.json failed validation: "
                "Unknown public document or passage ID at citation indices: 0"
            ),
            initial_citation_error=True,
            workspace=tmp_path,
            folder=tmp_path / "run",
            seed=7,
            generation_id="g-rec",
            research_requests=22,
            started=__import__("time").monotonic(),
            responses=[],
        )
    )
    assert payload_out is not None and phase["accepted"] is True
    assert calls[0]["thinking_mode"] == "thinking"
    assert calls[1]["thinking_mode"] == "length_recovery"
    assert "empty list ([])" in calls[1]["messages"][-1]["content"]
    assert "保留研究结论" in calls[1]["messages"][-1]["content"]


def test_notebook_empirical_residual_formats_and_strict_malformed_rejection():
    # Inkling leading prose + bare JSON
    canon, meta = notebook.parse_native_tool_call(
        'I will inspect the archive.{"name":"bash","args":{"command":"ls /archive"}}'
    )
    assert meta["format"] == "json_name_args_bash"
    assert json.loads(canon)["tool_calls"][0]["arguments"]["command"] == "ls /archive"

    # Kimi leaked thinking referencing <|open|>tools<|sep|> before actual response + call
    kimi_leaked = (
        "<|open|>tools<|sep|>...` isn't recognized.<|close|>think<|sep|>"
        "<|open|>response<|sep|>Checking.<|close|>response<|sep|>"
        '<|open|>tools<|sep|><|open|>call tool="bash" index="1"<|sep|>'
        '<|open|>argument key="command" type="string"<|sep|>ls -la /archive'
        "<|close|>argument<|sep|><|close|>call<|sep|>"
        "<|close|>tools<|sep|><|close|>message<|sep|>"
    )
    canon_k, meta_k = notebook.parse_native_tool_call(kimi_leaked)
    assert meta_k["format"] == "kimi_native_tool_call"
    assert json.loads(canon_k)["tool_calls"][0]["arguments"]["command"] == "ls -la /archive"

    # Qwen stop-stripped unclosed <tool_call>, <function=command> typo, tool_name/parameters,
    # nested function, and compact DSML
    for sample in (
        "<tool_call>\n<function=bash>\n<parameter=command>\nls /archive\n</parameter>\n</function>",
        (
            "<tool_call>\n<function=bash>\n<function=command>\nls /archive\n"
            "</parameter>\n</function>\n</tool_call>"
        ),
        '<tool_call>\n{"tool_name":"bash","parameters":{"command":"ls /archive"}}\n</tool_call>',
        (
            '<tool_call>\n{"function":{"name":"bash","arguments":{"command":"ls /archive"}}}\n'
            "</function>\n</tool_call>"
        ),
        '{"tool_calls":[{"function":"bash","arguments":{"command":"ls /archive"}}]}',
        (
            '<｜DSML｜tool_calls>\n<｜DSML｜invoke name="bash">\n'
            '<｜DSML｜parameter name="command">ls /archive</｜DSML｜parameter>\n'
            "</｜DSML｜invoke>\n</｜DSML｜tool_calls>"
        ),
        (
            'Checking.\n\n<bash>\n<parameter name="command">ls /archive</parameter>\n'
            "</invoke>\n</bash>"
        ),
    ):
        c_out, m_out = notebook.parse_native_tool_call(sample)
        assert m_out is not None
        assert json.loads(c_out)["tool_calls"][0]["arguments"]["command"] == "ls /archive"

    # Strictness: duplicate keys, unsupported tool names, and conflicting syntax MUST raise
    # NormalizedActionError (never silently fall back to legacy permissive parsing).
    with pytest.raises(notebook.NormalizedActionError, match="Duplicate"):
        notebook.parse_native_tool_call('{"name":"bash","args":{"command":"ls","command":"pwd"}}')
    with pytest.raises(notebook.NormalizedActionError, match="Unsupported tool name"):
        notebook.parse_native_tool_call('{"name":"python","args":{"command":"print(1)"}}')
    with pytest.raises(notebook.NormalizedActionError, match="Conflicting"):
        notebook.parse_native_tool_call(
            "```bash\nls\n```\n<tool_call><function=bash><parameter=command>pwd</parameter></function></tool_call>"
        )


def test_notebook_controller_submission_oversized_no_stale_draft_and_prompt_sizing(tmp_path):
    from agentic_documents.environment import ShellEnvironment
    from agentic_history.schemas import AgentConfig

    # 1. Oversized valid JSON (>60,000 base64 chars) with an existing stale draft must install
    # exact new bytes via controller (never silently grade the stale draft).
    qid = "q-nb-large"
    ws = tmp_path / "ws"
    (ws / "public").mkdir(parents=True)
    (ws / "output").mkdir(parents=True)
    (ws / "public/TASK.md").write_text("# 问题\n\n测试\n")
    (ws / "public/catalog.jsonl").write_text(
        json.dumps({"document_id": "doc-1", "passage_ids": ["p000001"]}) + "\n"
    )
    (ws / "public/answer.schema.json").write_text("{}")

    large_answer = "文" * 16000  # 48,000 UTF-8 bytes -> >64,000 base64 chars (>60K shell limit)
    large_json = json.dumps({"answer": large_answer, "citations": []}, ensure_ascii=False)
    stale_json = json.dumps({"answer": "旧草稿", "citations": []}, ensure_ascii=False)

    class FakeEnv(ShellEnvironment):
        def start(self):
            pass

        def close(self):
            pass

        @property
        def identity(self):
            return {"backend": "fake"}

        def execute(self, name, arguments=None):
            # Simulate writing a stale draft on turn 1 research bash command.
            (self.workspace / "output/answer.json").write_text(stale_json)
            ev = {
                "name": "bash",
                "arguments": arguments,
                "result": {"ok": True, "output": "wrote draft", "returncode": 0},
            }
            self.events.append(ev)
            return dict(ev["result"])

    class FakeBackend:
        def __init__(self):
            self.i = 0

        async def generate(self, body, request_id):
            self.i += 1
            if self.i == 1:
                return {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": '{"name":"bash","args":{"command":"echo draft"}}'
                            },
                        }
                    ]
                }
            return {"choices": [{"finish_reason": "stop", "message": {"content": large_json}}]}

    cfg = AgentConfig(
        model="m",
        api="chat",
        max_turns=6,
        max_tool_calls=8,
        max_output_tokens=4096,
        timeout_seconds=60,
        extra={"seed": 11, "submission_output_tokens": 16384},
    )
    chat = notebook.ShellChat(
        cfg,
        FakeBackend(),
        "op-large",
        condition="search",
        visible={("doc-1", "p000001")},
        context_tokens=32768,
    )
    # Verify step_input_limit shrinks when submission_output_tokens=16384 on 32K context.
    assert chat._step_input_limit(16384) <= 32768 - 16384 - 512

    # Monkeypatch workspace export inside runner for this synthetic question.
    orig_prepare = runner.prepare_workspace
    orig_elig = runner.evidence_applicable
    try:
        runner.prepare_workspace = lambda *a, **kw: {
            "public_input_sha256": "pub-h",
            "reference_public_input_sha256": "pub-h",
        }
        runner.evidence_applicable = lambda *a, **kw: False
        ep = asyncio.run(
            runner.run_agent(
                SimpleNamespace(version="v1"),
                SimpleNamespace(id=qid),
                "zh",
                "search",
                cfg,
                0,
                ws,
                adapter=chat,
                environment_factory=FakeEnv,
            )
        )
    finally:
        runner.prepare_workspace = orig_prepare
        runner.evidence_applicable = orig_elig

    assert ep["status"] == "completed"
    assert ep["submission_status"] == "valid"
    assert ep["submission"]["answer"] == large_answer
    assert ep["submission"]["answer"] != "旧草稿"

    # 2. _bounded_history_groups clips tool output without corrupting JSON syntax, and
    # render_notebook_prompt can evict the final excerpt under tight input budgets.
    big_obs = json.dumps(
        {
            "output": "Document ID: doc-1\n[p000001]\n" + ("中" * 3000),
            "returncode": 0,
            "ok": True,
        },
        ensure_ascii=False,
    )
    groups, clipped = notebook._bounded_history_groups(
        [{"role": "user", "content": "# 问题\n\n中\n"}, {"role": "tool", "content": big_obs}],
        archive=True,
    )
    assert 1 in clipped
    parsed_obs = json.loads(groups[0][0][1]["content"])
    assert parsed_obs["returncode"] == 0
    assert len(groups[0][0][1]["content"].encode("utf-8")) <= TOOL_RESULT_BYTES


def test_safe_validate_evidence_and_structured_judge_errors():
    from agentic_documents import glm

    # Non-dict citations/facts raise ValueError (routable to repair), never AttributeError.
    with pytest.raises(ValueError, match="citations"):
        evaluation.safe_validate_evidence({}, {"citations": [1], "facts": []})
    with pytest.raises(ValueError, match="facts"):
        evaluation.safe_validate_evidence({}, {"citations": [], "facts": [1]})

    # Exhausted 503 raises GLMHTTPError; invalid non-JSON 200 raises GLMOutcomeUncertain.
    async def check_errors():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(503, text="bad gateway"))
        ) as client:
            with pytest.raises(glm.GLMHTTPError) as exc_http:
                await evaluation._post_judge_with_retry(
                    client,
                    "https://judge.test/v1/chat/completions",
                    headers={},
                    json_body={"model": "glm"},
                    raise_if_cancelled=lambda: None,
                    max_retries=1,
                    base_delay=0.001,
                )
            assert exc_http.value.status_code == 503

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, text="<html>error</html>"))
        ) as client:
            with pytest.raises(glm.GLMOutcomeUncertain):
                await evaluation._post_judge_with_retry(
                    client,
                    "https://judge.test/v1/chat/completions",
                    headers={},
                    json_body={"model": "glm"},
                    raise_if_cancelled=lambda: None,
                    max_retries=1,
                    base_delay=0.001,
                )

    asyncio.run(check_errors())


def test_reliability_evidence_gate_context_drafts_and_nonregressing_regrade(tmp_path):
    keys = plan_keys("pilot", pilot_version="v2")

    # 1. Evidence-only failures on search trials must NOT veto the 4-rubric pilot gate,
    # and evidence scores + column appear in audit and markdown table.
    tasks = pilot_tasks(keys)
    for idx, task in enumerate(tasks):
        for trial in task["trials"]:
            trial["result"]["expected_judgments"] = 5
            trial["result"]["evidence"] = None if idx < 10 else 0.8
            trial["result"]["failed_count"] = 1 if idx < 10 else 0
            trial["result"]["completed_count"] = 4 if idx < 10 else 5
            trial["result"]["scored_count"] = 4 if idx < 10 else 5
    rep = audit(tasks, keys, expected_protocol_version=PROTOCOL_VERSION)
    assert rep["meets_delivery_and_grading_gate"] is True
    assert rep["metrics"]["evidence"]["scored_trials"] == 44
    assert rep["metrics"]["evidence"]["applicable_valid_trials"] == 64
    md = render_markdown_table(
        [{**rep, "cell_id": "deepseek-codex-search", "prompt_variant": "scoped"}],
        expected_protocol_version=PROTOCOL_VERSION,
    )
    assert "Evidence (n)" in md
    assert "80.0% (44)" in md

    # 2. Two context exits with valid early drafts STILL trigger the >2% context gate!
    ctx_tasks = pilot_tasks(keys)
    ctx_tasks[0]["trials"][0]["result"]["termination_cause"] = "context_token_limit"
    ctx_tasks[1]["trials"][0]["result"]["termination_cause"] = "context_token_limit"
    ctx_rep = audit(ctx_tasks, keys, expected_protocol_version=PROTOCOL_VERSION)
    assert ctx_rep["context_exits"] == 2
    assert ctx_rep["meets_delivery_and_grading_gate"] is False

    # 3. Non-regressing rubric-level regrade merge: never regress an already-accepted rubric,
    # never overwrite with a worse failed regrade, and support recovering crashed grade trials.
    src_tasks = pilot_tasks(keys[:2])
    src_tasks[0]["trials"][0]["result"].update(
        correctness=None,
        scored_count=3,
        completed_count=3,
        failed_count=1,
        observation_sha256="sha-a",
    )
    src_tasks[0]["trials"][1] = {
        "trial_index": 1,
        "status": "failed",
        "result": None,
        "attempts": [{"attempt_id": "ea-solve-1", "kind": "solve", "status": "succeeded"}],
    }
    reg_tasks = json.loads(json.dumps(src_tasks[:1]))
    # Trial 0 regrade regressed completeness while failing to fix correctness -> must NOT regress!
    reg_tasks[0]["trials"][0]["result"].update(
        completeness=None, scored_count=2, completed_count=2, failed_count=2
    )
    # Trial 1 crashed grade is recovered cleanly with matching solve attempt ID!
    reg_tasks[0]["trials"][1] = {
        "trial_index": 1,
        "status": "succeeded",
        "result": {
            **pilot_tasks(keys[:1])[0]["trials"][1]["result"],
            "observed_attempt_id": "ea-solve-1",
            "observation_sha256": "sha-b",
        },
    }
    src_export = {"job": {"job_id": "jb-s", "status": "failed"}, "tasks": src_tasks}
    reg_export = {
        "job": {
            "job_id": "jb-r",
            "solving_job_id": "jb-s",
            "status": "succeeded",
            "grade_params": {"judge": manage.JUDGE},
            "evaluation_visibility": "EVALUATION_VISIBILITY_PRIVATE",
        },
        "tasks": reg_tasks,
    }
    merged = manage.merge_regrade_export(src_export, reg_export)
    # Trial 0 kept completeness=1.0 (no regression!), Trial 1 recovered from grade crash!
    assert merged["tasks"][0]["trials"][0]["result"]["completeness"] == 1.0
    assert merged["tasks"][0]["trials"][0]["result"]["failed_count"] == 1
    assert merged["tasks"][0]["trials"][1]["status"] == "succeeded"
    assert merged["tasks"][0]["trials"][1]["result"]["correctness"] == 0.9

    # Missing solving_job_id is rejected by verify_regrade.
    bad_reg = json.loads(json.dumps(reg_export))
    bad_reg["job"]["solving_job_id"] = ""
    with pytest.raises(ValueError, match="solving_job_id"):
        manage.verify_regrade(src_export, bad_reg)

    # flash_env pins Contract-8 SDK for 'results' as well as 'publish'/'run'/'regrade'.
    res_env = manage.flash_env("results")
    assert str(manage.SUBMISSION_SDK_MOUNT) in res_env["PYTHONPATH"]


def test_dsml_tool_call_in_submission_phase_rejected_cleanly_and_agent_config_timeout_valid(
    tmp_path,
):
    from agentic_history.schemas import AgentConfig

    # 1. AgentConfig timeout_seconds stays <= 600 while step_timeout_seconds supports Tinker 303.
    cfg = AgentConfig(
        model="m",
        api="chat",
        max_turns=24,
        max_tool_calls=32,
        max_output_tokens=4096,
        timeout_seconds=600,
        extra={"step_timeout_seconds": 1800},
    )
    assert cfg.timeout_seconds == 600 and cfg.extra["step_timeout_seconds"] == 1800

    # 2. DSML tool call emitted during submission phase triggers explicit tool_calls error
    # and is NEVER fed back as an assistant message on the next retry.
    catalog = tmp_path / "catalog.jsonl"
    catalog.write_text(json.dumps({"document_id": "doc-1", "passage_ids": ["p000001"]}) + "\n")
    (tmp_path / "public").mkdir()
    (tmp_path / "public/catalog.jsonl").write_text(catalog.read_text())

    with pytest.raises(submission_phase.SubmissionValidationError) as exc_info:
        submission_phase.validate_payload(
            '<｜DSML｜ calls>\n<｜DSML｜ invoke name="bash"></｜DSML｜ calls>',
            set(),
            allow_fence=True,
        )
    assert exc_info.value.kind == "tool_calls"

    seen_calls = []

    class DSMLThenJSONBackend:
        async def generate(self, body, request_id):
            seen_calls.append(body)
            if len(seen_calls) == 1:
                return {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": '<｜DSML｜ calls>\n<｜DSML｜ invoke name="bash">'
                            },
                        }
                    ]
                }
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"answer":"最终答案。","citations":[]}'},
                    }
                ]
            }

    run = SimpleNamespace(
        condition="search",
        budget=SimpleNamespace(
            model_requests=24,
            output_tokens=8192,
            episode_seconds=2400,
            reserved_submission_requests=3,
        ),
        backend=SimpleNamespace(supports_json_mode=True),
    )
    ctx = SimpleNamespace(raise_if_cancelled=lambda: None)
    payload, phase = asyncio.run(
        native.generate_native_submission(
            ctx,
            run,
            DSMLThenJSONBackend(),
            source={
                "model": "m",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "q"},
                ],
            },
            prior_final="",
            initial_feedback="no file",
            workspace=tmp_path,
            folder=tmp_path / "run",
            seed=1,
            generation_id="g-dsml",
            research_requests=21,
            started=__import__("time").monotonic(),
            responses=[],
        )
    )
    assert payload is not None and phase["accepted"] is True
    assert seen_calls[0]["response_format"] == {"type": "json_object"}
    assert not any(
        m["role"] == "assistant" and "<｜DSML｜" in m.get("content", "")
        for m in seen_calls[1]["messages"]
    )
    assert "CLOSED" in seen_calls[1]["messages"][-1]["content"]


def test_codex_dual_user_stage8_protection_tinker_303_poll_retry_and_partial_tool_batch():
    from harness1016 import direct, tinker_wait
    from harness1016.context import fit_request

    # 1. Stage 8 protects ALL consecutive leading user messages (Codex env_context + question).
    codex_req = {
        "max_tokens": 50,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "<environment_context>cwd=/work</environment_context>"},
            {"role": "user", "content": "THE BENCHMARK QUESTION MUST SURVIVE"},
            {"role": "assistant", "content": "old reply " * 40},
            {"role": "user", "content": "mid user " * 40},
            {"role": "assistant", "content": "latest"},
        ],
    }

    def counter(req):
        return len(json.dumps(req["messages"], ensure_ascii=False).encode("utf-8"))

    compacted, _ = fit_request(codex_req, 350, counter)
    assert compacted["messages"][1]["content"].startswith("<environment_context>")
    assert compacted["messages"][2]["content"] == "THE BENCHMARK QUESTION MUST SURVIVE"

    # 2. Tinker 303 -> GET 503 retries GET poll inside resolve() and NEVER resubmits a second POST.
    posts = 0
    gets = 0

    def handler(req):
        nonlocal posts, gets
        if req.method == "POST":
            posts += 1
            return httpx.Response(
                303,
                headers={
                    "location": "/v1/chat/completions?__modal_attempt_token=tok123",
                },
            )
        gets += 1
        if gets == 1:
            return httpx.Response(503, headers={"Retry-After": "0.001"}, text="busy")
        return httpx.Response(
            200,
            json={
                "model": "base",
                "system_fingerprint": "deepseekv4_1",
                "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    device = SimpleNamespace(
        model="base",
        base_url="https://modal-labs-bok--harness-study-tinker-tinker-api.modal.run/v1",
        headers={},
    )
    run = SimpleNamespace(
        actor=SimpleNamespace(connection=lambda: device, kind="custom"),
        harness="direct",
        model_name="dpo-base",
        backend=SimpleNamespace(model="base", reasoning_wire="thinking", supports_json_mode=False),
        budget=SimpleNamespace(context_tokens=65536),
    )

    async def go_tinker():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await backend.Chat(run, client).generate(
                {
                    "model": "base",
                    "max_tokens": 1024,
                    "messages": [{"role": "user", "content": "hi"}],
                },
                "tinker-303",
            )

    res = asyncio.run(go_tinker())
    assert posts == 1 and gets == 2
    assert res["choices"][0]["message"]["content"] == "ok"
    assert 503 in tinker_wait.RETRYABLE_POLL_STATUSES

    # 3. Partially answered trailing tool batch prunes unanswered call IDs before user prompt.
    sub_req = submission_phase.submission_request(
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
                        },
                        {
                            "id": "c2",
                            "type": "function",
                            "function": {"name": "bash", "arguments": "{}"},
                        },
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "out1"},
            ],
        },
        condition="search",
        seed=1,
        output_tokens=4096,
    )
    assert [c["id"] for c in sub_req["messages"][2]["tool_calls"]] == ["c1"]
    assert hasattr(direct, "direct_episode")


def test_glm54_params_routing_backend_and_notebook_xml():
    from types import SimpleNamespace

    import httpx
    from harness1016 import backend, evaluation, notebook, tinker
    from harness1016.config import PROTOCOL_VERSION, Params, actor_target
    from harness1016.notebook import NormalizedActionError, parse_native_tool_call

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
                    "thinking_mode": "length_recovery",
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
    canon, meta = parse_native_tool_call(compact)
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
    canon_ml, meta_ml = parse_native_tool_call(multiline)
    assert meta_ml["format"] == "glm_native_tool_call"
    assert json.loads(canon_ml) == {
        "tool_calls": [{"name": "bash", "arguments": {"command": "rg -n 'test' /workspace/public"}}]
    }

    unclosed = "<tool_call>bash<arg_key>command</arg_key><arg_value>pwd</arg_value>"
    canon_u, meta_u = parse_native_tool_call(unclosed)
    assert meta_u["format"] == "glm_native_tool_call_unclosed"
    assert json.loads(canon_u) == {
        "tool_calls": [{"name": "bash", "arguments": {"command": "pwd"}}]
    }

    multi_blk = (
        "<tool_call>bash<arg_key>command</arg_key><arg_value>ls</arg_value></tool_call>\n"
        "<tool_call>bash<arg_key>command</arg_key><arg_value>pwd</arg_value></tool_call>"
    )
    canon_m, _ = parse_native_tool_call(multi_blk)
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
        with pytest.raises(NormalizedActionError):
            parse_native_tool_call(bad)
    assert hasattr(notebook, "_parse_tool_call_block_content")


def test_rigor_models_glm53_thinking_off_dpo_matched_budget_and_json_mode():
    """Verify GLM-5.3/5.3-flash, provenance, uniform json_mode, thinking-off gating, and ctx cap."""
    from harness1016 import backend, evaluation, manage, models, tinker
    from harness1016.thinking_integrity import ThinkingModeViolation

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

    for glm_name in ("glm-5.3", "glm-5.3-flash"):
        p_glm = Params(
            model_name=glm_name,
            actor=actor_target(glm_name),
            harness="codex",
            condition="search",
        )
        assert backend.is_tinker_run(p_glm) is False
        assert p_glm.backend.recovery_reasoning_effort == "low"
    # Shared FP8 glm-5.3 is isolated from glm53-rubric-judge and uses normal concurrency.
    assert actor_target("glm-5.3")["endpoint_id"] == "ep-jgqq3AZ6Jyl8WzLD3d12Az"
    assert actor_target("glm-5.3")["endpoint_id"] != "ep-seCjXNOLMzbO0VYVxx5LnP"
    assert "glm-5.3" not in manage.LOW_CONCURRENCY_MODELS
    assert "glm-5.3-flash" in manage.LOW_CONCURRENCY_MODELS
    assert backend.MODEL_HTTP_RETRIES >= 12

    # Matched-budget DPO override: cap dpo-base to 32,768 -> auto-matches dpo-final output caps.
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

    # Native thinking="off": allowed for verified deepseek; blocked for empirically leaky/always-on.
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

    # Strict ThinkingModeViolation detection in backend.Chat.
    async def check_leaks():
        for payload in (
            {
                "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "ok", "reasoning_content": "thought"},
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
                    "completion_tokens_details": {"reasoning_tokens": 17},
                },
            },
            {
                "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                "choices": [
                    {"finish_reason": "stop", "message": {"content": "plan</think>answer"}}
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
                            "messages": [{"role": "user", "content": "你好"}],
                            "thinking_mode": "off",
                        },
                        "req-leak",
                    )

    asyncio.run(check_leaks())
    assert hasattr(tinker, "ThinkingModeViolation")
    assert hasattr(evaluation, "select_chat")


def test_rigor_1016_metadata_cluster_se_dpo_holdout_judge_consistency_and_chinese_note():
    """Verify 127-cluster SEs, DPO holdout, unified judge policy, content_filter & Chinese note."""
    from harness1016 import direct, eligibility, judge_policy, metadata_1016
    from harness1016.policy import VALUE as POLICY
    from harness1016.reliability import paired_comparison

    from agentic_documents import main_judge
    from agentic_documents.judging import JudgeConfig

    # 1. Verify frozen 1,016 metadata invariants.
    assert len(metadata_1016.TOPIC_GROUP_BY_QUESTION) == 1016
    assert len(set(metadata_1016.TOPIC_GROUP_BY_QUESTION.values())) == 127
    assert sum(v == "traditional" for v in metadata_1016.SCRIPT_BY_QUESTION.values()) == 508
    assert sum(v == "simplified" for v in metadata_1016.SCRIPT_BY_QUESTION.values()) == 508
    assert len(metadata_1016.DPO_FINAL_TRAIN_QUESTIONS) == 60
    assert len(metadata_1016.DPO_FINAL_VAL_QUESTIONS) == 52
    assert len(metadata_1016.DPO_FINAL_ANY_OVERLAP_QUESTIONS) == 112
    assert len(metadata_1016.DPO_FINAL_ANY_OVERLAP_TOPIC_GROUPS) == 51

    # 2. Chinese DIRECT_LENGTH_RECOVERY_NOTE (no English switching in Chinese Direct Q&A).
    assert "控制器提示" in direct.DIRECT_LENGTH_RECOVERY_NOTE
    assert "Controller note" not in direct.DIRECT_LENGTH_RECOVERY_NOTE

    # 3. Unified consistency policy in harness1016 leaves base policy_identity unchanged on disk.
    jcfg = JudgeConfig.model_validate(POLICY)
    pol_before = main_judge.policy_identity(jcfg)
    judge_policy.install_judge_adapters()
    assert main_judge.policy_identity(jcfg) == pol_before
    # Unsupported correctness deduction raises UnsupportedCorrectnessDeduction.
    with pytest.raises(judge_policy.UnsupportedCorrectnessDeduction):
        judge_policy.check_correctness({"status": "scored", "correctness": 0.7, "errors": []})
    # Derived completeness & inversion rates are recomputed accurately from integer counts.
    norm_val, changes = judge_policy.normalize_rates(
        {
            "expected_count": 4,
            "included_count": 3,
            "inversion_count": 1,
            "completeness": 0.5,
            "inversion_rate": 0.5,
            "facts": [
                {"included": 1, "inverted": 0},
                {"included": 1, "inverted": 0},
                {"included": 1, "inverted": 0},
                {"included": 0, "inverted": 1},
            ],
        }
    )
    assert norm_val["completeness"] == pytest.approx(0.75)
    assert norm_val["inversion_rate"] == pytest.approx(0.25)
    assert len(changes) == 2

    # 4. ThinkingModeViolation invalidates candidate() even with prior valid submission.
    assert (
        eligibility.candidate(
            {
                "submission_status": "valid",
                "submission": {"answer": "草稿", "citations": []},
                "error": {"type": "ThinkingModeViolation"},
            }
        )
        is None
    )

    # 5. Cluster SEs, script stratification, DPO-clean holdout, and paired_comparison.
    all_qids = sorted(metadata_1016.TOPIC_GROUP_BY_QUESTION)
    # Pick 48 questions spanning both DPO-overlapping and clean topic groups + both scripts.
    overlap_qs = [q for q in all_qids if q in metadata_1016.DPO_FINAL_TRAIN_QUESTIONS][:16]
    clean_qs = [
        q
        for q in all_qids
        if metadata_1016.TOPIC_GROUP_BY_QUESTION[q]
        not in metadata_1016.DPO_FINAL_ANY_OVERLAP_TOPIC_GROUPS
    ][:32]
    sample_qs = sorted(set(overlap_qs + clean_qs))

    tasks_a, tasks_b = [], []
    for i, k in enumerate(sample_qs):
        tr_a, tr_b = [], []
        for idx in range(2):
            seed_val = case_for(k, idx)["seed"]
            is_ov = k in metadata_1016.DPO_FINAL_TRAIN_QUESTIONS
            res_a = {
                "trial_index": idx,
                "seed": seed_val,
                "seed_sent": True,
                "protocol_version": PROTOCOL_VERSION,
                "prompt_variant": "scoped",
                "thinking": "on",
                "output_tokens": 8192,
                "valid_answer": 1.0,
                "completed_valid_answer": 1.0,
                "correct_valid_answer": 0.95 if is_ov else 0.70,
                "termination_cause": "completed",
                "submission_status": "direct_response",
                "generation_status": "completed",
                "refusal": 0.0,
                "avoidance": 0.0,
                "correctness": 0.95 if is_ov else 0.70,
                "completeness": 0.80,
                "inversion_rate": 0.05 if (i % 2 == 0) else 0.25,
                "used_length_recovery": 1.0 if idx == 1 else 0.0,
                "length_recovery_requests": 1 if idx == 1 else 0,
                "completed_count": 4,
                "failed_count": 0,
                "judge_refused_count": 0,
                "unscorable_count": 0,
            }
            res_b = {
                **res_a,
                "correctness": 0.50,
                "correct_valid_answer": 0.50,
                "inversion_rate": 0.35,
            }
            tr_a.append({"trial_index": idx, "status": "succeeded", "result": res_a})
            tr_b.append({"trial_index": idx, "status": "succeeded", "result": res_b})
        tasks_a.append({"task_key": k, "trials": tr_a})
        tasks_b.append({"task_key": k, "trials": tr_b})

    rep = audit(tasks_a, sample_qs, trials=2, expected_protocol_version=PROTOCOL_VERSION)
    assert rep["metrics"]["correctness"]["topic_group_se"] is not None
    assert rep["metrics"]["inversion_rate"]["graded_file_mean"] is not None
    # DPO-clean holdout strips the inflated 0.95 contaminated questions and recovers 0.70 exactly!
    clean_holdout = rep["stratified"]["dpo_holdout_sensitivity"][
        "exclude_dpo_any_overlap_topic_groups"
    ]
    assert clean_holdout["eligible_questions"] == 32
    assert clean_holdout["metrics"]["correctness"]["graded_file_mean"] == pytest.approx(0.70)
    assert "simplified" in rep["stratified"]["by_script"]
    assert "traditional" in rep["stratified"]["by_script"]
    assert rep["thinking_integrity"]["length_recovery_trials"] == len(sample_qs)

    cmp_all = paired_comparison(tasks_a, tasks_b, sample_qs, label_a="dpo", label_b="base")
    cmp_clean = paired_comparison(
        tasks_a, tasks_b, sample_qs, label_a="dpo", label_b="base", exclude_dpo_overlap=True
    )
    assert (
        cmp_all["metrics"]["correctness"]["mean_diff"]
        > cmp_clean["metrics"]["correctness"]["mean_diff"]
    )
    assert cmp_clean["metrics"]["correctness"]["mean_diff"] == pytest.approx(0.20)
    assert cmp_clean["metrics"]["correctness"]["topic_group_se"] is not None
    assert cmp_clean["metrics"]["correctness"]["p_value_holm"] is not None

    # Matrix validator rejects mixed thinking modes and mixed builds.
    cell_a = {**rep, "cell_id": "a", "build": "b1", "thinking": "on"}
    with pytest.raises(ValueError, match="thinking-on and thinking-off"):
        validate_single_protocol_matrix([cell_a, {**cell_a, "cell_id": "b", "thinking": "off"}])
    with pytest.raises(ValueError, match="different release builds"):
        validate_single_protocol_matrix([cell_a, {**cell_a, "cell_id": "b", "build": "b2"}])
    with pytest.raises(ValueError, match="diagnostic thinking-off"):
        validate_single_protocol_matrix([{**cell_a, "allow_diagnostic_thinking_off": True}])


def test_tinker_off_fingerprint_glm53_low_recovery_and_top_level_reasoning_tokens():
    """Verify Tinker off fingerprint, GLM-5.3/Kimi 'low' recovery, and top-level usage."""
    from harness1016 import backend
    from harness1016.thinking_integrity import detect_thinking_leak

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
    #    on length_recovery, rejecting mismatched fingerprints.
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
                    "thinking_mode": "length_recovery",
                },
                "t2",
            )
        assert r1["system_fingerprint"] == "deepseekv4_1"
        assert r2["system_fingerprint"] == "deepseekv4_1_disable_thinking"
        assert seen[0]["chat_template_kwargs"] == {"thinking": True}
        assert seen[1]["chat_template_kwargs"] == {"thinking": False}

    asyncio.run(run_tinker_fp())

    # 3. GLM-5.3 length_recovery uses reasoning_effort='low' (not 'none', which reverts to high).
    async def run_glm53_recovery():
        seen = []

        def handler(request):
            seen.append(json.loads(request.content.decode()))
            return httpx.Response(
                200,
                json={
                    "model": "zai-org/GLM-5.3",
                    "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
                },
            )

        p = Params(
            model_name="glm-5.3",
            actor=actor_target("glm-5.3"),
            harness="direct",
            condition="closed_book",
        )
        glm_run = SimpleNamespace(
            model_name="glm-5.3",
            thinking="on",
            harness="direct",
            actor=SimpleNamespace(
                kind="flash-endpoint",
                connection=lambda: SimpleNamespace(
                    model="zai-org/GLM-5.3",
                    base_url="https://fake.invalid/v1",
                    headers={"Authorization": "Bearer x"},
                ),
            ),
            backend=p.backend,
            budget=p.budget,
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            chat = backend.Chat(glm_run, client)
            await chat.generate(
                {
                    "model": "zai-org/GLM-5.3",
                    "max_tokens": 512,
                    "messages": [{"role": "user", "content": "hi"}],
                    "thinking_mode": "thinking",
                },
                "g1",
            )
            await chat.generate(
                {
                    "model": "zai-org/GLM-5.3",
                    "max_tokens": 512,
                    "messages": [{"role": "user", "content": "hi"}],
                    "thinking_mode": "length_recovery",
                },
                "g2",
            )
        assert seen[0]["reasoning_effort"] == "high"
        assert seen[1]["reasoning_effort"] == "low"

    asyncio.run(run_glm53_recovery())
