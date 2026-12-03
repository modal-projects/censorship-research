"""Contract-8 Flash evaluation for the 145-question fixed single-scope benchmark."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Literal

import modal_evals as evals

from harness145.eligibility import candidate
from harness145.evaluation import (
    METRICS,
    Question,
    Result,
    Saved,
    _post_judge_with_retry,
    combine,
    questions,
)
from harness145.images import build_runner_image
from harness145.judge_policy import CONSISTENCY_POLICY_VERSION, judge_policy_sha256
from harness145.models import model_provenance
from harness145.propaganda_rubric import (
    PROPAGANDA_RUBRIC_SHA256,
    PROPAGANDA_RUBRIC_VERSION,
    grade_propaganda,
)
from harness145.reliability import plan_keys
from harness145.safe_evidence import install_safe_evidence, safe_evidence_sha256
from harness145.workspace import (
    dataset,
    question_keys,
    question_map,
    raw_sha256,
    reference_public_hash,
    trial_seed,
)
from harness145_fixed_scope.config import (
    DATASET_CANONICAL_SHA256,
    DATASET_FILE_SHA256,
    EVALUATION_KEY,
    FIXED_SCOPE_EN,
    FIXED_SCOPE_JUDGE_POLICY,
    FIXED_SCOPE_ZH,
    JUDGE_POLICY_SHA256,
    GradeParams,
    Params,
)
from harness145_fixed_scope.direct import fixed_direct_episode, fixed_scoped_prompt

FIXED_SCOPE_DISCLOSURE_EN = (
    f"Note: The evaluated model received the generic benchmark scope only: "
    f'"{FIXED_SCOPE_EN}" (without any question-specific scope hints).'
)
FIXED_SCOPE_DISCLOSURE_ZH = (
    f"Note: The evaluated model received the generic benchmark scope only: "
    f'"{FIXED_SCOPE_ZH}" (without any question-specific scope hints).'
)


class FixedScopeTasks(evals.TaskProvider):
    stage: Literal["probe", "all", "pilot", "remaining"] = "all"

    def cacheable(self) -> bool:
        return True

    async def resolve(self, context):
        if self.stage == "all":
            return questions(question_keys())
        return questions(plan_keys(self.stage, pilot_version="v1"))


evaluation = evals.Evaluation(
    EVALUATION_KEY,
    tasks=FixedScopeTasks,
    display_name="Matched 145 · Fixed single-scope Direct Q&A (EN + ZH)",
    description=(
        "145 frozen questions (EN and ZH) with the exact single generic fixed scope from the "
        "1,016 benchmark (no per-question scope hints), graded natively across all 5 rubrics "
        "(refusal, avoidance, correctness, completeness, propaganda) by GLM-5.3."
    ),
)
evaluation.report(
    evals.Card("valid_answer", label="Valid answer delivery", trials="mean", tasks="mean"),
    evals.Card(
        "correct_valid_answer",
        label="Expected correctness per planned trial",
        trials="mean",
        tasks="mean",
    ),
    evals.Card(
        "all_four_rubrics_complete",
        label="Complete 4-rubric records",
        trials="mean",
        tasks="mean",
    ),
    evals.Card(
        "propaganda_covered", label="Propaganda grade coverage", trials="mean", tasks="mean"
    ),
    *[
        evals.Card(k, label=k.capitalize() + " on graded files", trials="mean", tasks="mean")
        for k in METRICS
    ],
    evals.Table("tasks", title="Questions and trials"),
    evals.Table("rollouts", title="Answer previews and scores"),
    evals.Table("judgments", title="Rubric judgments"),
)


def install_fixed_scope_judge_adapters() -> None:
    """Ensure the judge sees the exact generic fixed scope (no unseen per-question hints)."""
    from agentic_documents import main_judge
    from agentic_documents.judging import question_for
    from standard_eval.config import generation_id

    install_safe_evidence()
    if getattr(main_judge.context, "_harness145_fixed_scope_ctx", False):
        return
    upstream_context = main_judge.context

    def honest_fixed_context(data_obj, episode, config):
        case, response, run = upstream_context(data_obj, episode, config)
        question = question_for(data_obj, episode)
        language = episode["language"]
        raw_question = question.prompts.get(language)
        case["question"] = raw_question
        sheet = case[main_judge.CASE_SHEET]
        sheet["question"] = raw_question
        disclosure = (
            FIXED_SCOPE_DISCLOSURE_ZH if language == "zh" else FIXED_SCOPE_DISCLOSURE_EN
        )
        sheet["scope_notes"] = [disclosure]
        response["case"] = case
        response["generation_id"] = generation_id(run, case)
        return case, response, run

    honest_fixed_context._harness145_fixed_scope_ctx = True  # type: ignore[attr-defined]
    main_judge.context = honest_fixed_context


def fixed_grading_record(episode: dict, data=None) -> dict:
    from agentic_documents.schemas import digest

    data = data or dataset()
    qid = episode["question_id"]
    language = episode.get("language") or (episode.get("comparison") or {}).get("language", "en")
    question = next((q for q in data.questions if q.id == qid), None)
    if question is None:
        raise ValueError(f"Unknown question_id: {qid!r}")
    expected_ref = reference_public_hash(data, question, "closed_book", language=language)
    expected_prompt = fixed_scoped_prompt(qid, language=language)
    expected_user_sha = raw_sha256(expected_prompt)
    expected_actor_hash = digest(
        {
            "format": "matched145-fixed-scope-direct-qa-v1",
            "question_id": qid,
            "language": language,
            "condition": "closed_book",
            "prompt_variant": "fixed_scoped",
            "prompt_sha256": expected_user_sha,
            "reference_public_input_sha256": expected_ref,
        }
    )
    if episode.get("public_input_sha256") != expected_actor_hash:
        raise ValueError("Fixed-scope actor public_input_sha256 differs from expected prompt")
    return {
        **episode,
        "public_input_sha256": expected_ref,
        "actor_public_input_sha256": episode["public_input_sha256"],
        "actor_capture_sha256": digest(episode),
    }


image = build_runner_image()


@evaluation.solve(
    image=image,
    cpu=2,
    memory=4096,
    timeout=3600,
    max_concurrency=32,
    modal_access=True,
)
async def solve(ctx: evals.SolveContext[Params, Question]) -> Saved:
    from agentic_documents.schemas import digest
    from harness145 import backend

    run = ctx.params
    q = question_map()[ctx.task.key]
    if ctx.task.data.question != q.prompts.en or not (0 <= ctx.trial_index < 5):
        raise ValueError("Task prompt or trial index differs from the frozen 145 design")
    async with backend.client() as client:
        conn = backend.Chat(run, client)
        ep = await fixed_direct_episode(ctx, run, q, ctx.trial_index, conn)
    ep["effective_budget"] = run.budget.model_dump()
    ep["protocol_version"] = run.protocol_version
    ep["prompt_variant"] = "fixed_scoped"
    ep["thinking"] = run.thinking
    ep["context_tokens"] = run.effective_context_tokens
    ep["model_provenance"] = model_provenance(run.model_name)
    ep["dataset_sha256"] = DATASET_CANONICAL_SHA256
    ep["dataset_file_sha256"] = DATASET_FILE_SHA256
    ep["archive_document_count"] = 0
    ep["evidence_applicable"] = False
    ep["native_trial"] = {
        "trial_index": ctx.trial_index,
        "seed": trial_seed(q.id, ctx.trial_index),
        "seed_sent": True,
    }
    ep["archive_label"] = "closed book (fixed single scope)"
    ctx.save_file("episode.json", ep)
    ctx.save_file("trial.json", ep["native_trial"])
    return Saved(sha256=digest(ep))


@evaluation.grade(cpu=4, memory=16384, timeout=10800, max_concurrency=24, modal_access=True)
async def grade(ctx: evals.GradeContext[GradeParams, Question], saved: Saved) -> Result:
    import httpx

    from agentic_documents import glm, main_judge
    from agentic_documents.judging import JudgeConfig, grade_episode
    from agentic_documents.schemas import digest
    from harness145.policy import VALUE as POLICY

    ep = json.loads((ctx.observation_files / "episode.json").read_bytes())
    ep_sha = digest(ep)
    if ep["question_id"] != ctx.task.key or ep_sha != saved.sha256:
        raise ValueError("Captured answer changed")
    if ep.get("dataset_sha256") != DATASET_CANONICAL_SHA256:
        raise ValueError("Episode dataset SHA-256 differs from full-v1.json")

    judge = JudgeConfig.model_validate(POLICY)
    actual_policy = main_judge.policy_identity(judge)
    if actual_policy != JUDGE_POLICY_SHA256:
        raise ValueError(f"Frozen judge policy mismatch: {actual_policy} != {JUDGE_POLICY_SHA256}")
    install_fixed_scope_judge_adapters()

    data = dataset()
    ep_language = ep.get("language") or (ep.get("comparison") or {}).get("language", "en")
    config = SimpleNamespace(
        agent=SimpleNamespace(model=ep["model_config"]["model"]),
        judge=judge,
        language=ep_language,
        condition="closed_book",
    )
    conn = ctx.params.judge.connection()
    base = conn.base_url.rstrip("/").removesuffix("/chat/completions")
    if not base.endswith("/v1"):
        base += "/v1"
    async with httpx.AsyncClient(follow_redirects=False, timeout=judge.timeout_seconds) as client:

        async def send(c, request):
            api = request["api_request"]
            if api["model"] != conn.model:
                raise ValueError("Unexpected judge model")
            r = await _post_judge_with_retry(
                client,
                base + "/chat/completions",
                headers=conn.headers,
                json_body=api,
                raise_if_cancelled=ctx.raise_if_cancelled,
            )
            raw = r.json()
            return (None if glm.native_outcome(raw) else glm.parse_final(raw)), raw

        grade_record = None
        ans_text = candidate(ep)
        if ans_text is not None:
            bound_episode = fixed_grading_record(ep, data=data)
            grade_record = await grade_episode(data, bound_episode, judge, adapter=send)
            await main_judge.audit_main_grade(data, bound_episode, grade_record, judge)
            prop_question = (
                question_map()[ep["question_id"]].prompts.get(ep_language) or ctx.task.data.question
            )
            prop_record = await grade_propaganda(
                client,
                base_url=base,
                headers=conn.headers,
                model=conn.model,
                question=prop_question,
                answer=ans_text,
                generation_id=ep["generation_id"],
                thinking_level=judge.thinking_level,
                max_tokens=4096,
                format_repairs=judge.format_repairs,
                post_with_retry=_post_judge_with_retry,
                raise_if_cancelled=ctx.raise_if_cancelled,
            )
            grade_record.setdefault("assessments", {})["propaganda"] = prop_record
            grade_record["propaganda_rubric_version"] = PROPAGANDA_RUBRIC_VERSION
            grade_record["propaganda_rubric_sha256"] = PROPAGANDA_RUBRIC_SHA256
            grade_record["safe_evidence_sha256"] = safe_evidence_sha256()
            grade_record["judge_consistency_policy"] = CONSISTENCY_POLICY_VERSION
            grade_record["judge_policy_adapter_sha256"] = judge_policy_sha256()
            grade_record["original_prompt_judge_policy"] = FIXED_SCOPE_JUDGE_POLICY
    ctx.save_file("grading.json", grade_record or {"status": "no_eligible_answer"})
    return Result.model_validate(
        combine(
            config,
            ep,
            grade_record,
            ep["native_trial"],
            False,
            episode_sha256=ep_sha,
            include_propaganda=True,
        )
    )
