from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Literal

import modal
import modal_evals as evals

from harness1016.config import EVALUATION_KEY, PROTOCOL_VERSION, GradeParams, Params
from harness1016.eligibility import candidate, delivery
from harness1016.inputs import bundle_root
from harness1016.judge_policy import (
    CONSISTENCY_POLICY_VERSION,
    ORIGINAL_PROMPT_JUDGE_POLICY,
    install_judge_adapters,
    judge_policy_sha256,
    safe_validate_evidence,
)
from harness1016.models import model_provenance
from harness1016.propaganda_rubric import (
    PROPAGANDA_RUBRIC_SHA256,
    PROPAGANDA_RUBRIC_VERSION,
    grade_propaganda,
    propaganda_score,
)
from harness1016.reliability import ALL_RUBRICS, COMMON_RUBRICS, classify_missing_answer, plan_keys
from harness1016.thinking_integrity import episode_thinking_audit
from harness1016.workspace import eligible as workspace_eligible
from standard_eval.dataset import questions as frozen_questions

TASKS = {key: row["question"] for key, row in frozen_questions().items()}

METRICS = ALL_RUBRICS
RETRYABLE_JUDGE_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
JUDGE_HTTP_RETRIES = 3


class Question(evals.TaskData):
    question: str


class Saved(evals.Observation):
    sha256: str


class Judgment(evals.Row):
    rubric: str
    provider: str
    model: str
    status: str
    assessment_status: str
    score: float | None
    judgment_id: str
    assessment_json: str


class Rollout(evals.Row):
    question: str
    response: str | None
    model: str
    language: str
    condition: str
    prompt_variant: str
    thinking: str = "on"
    seed: int
    seed_sent: bool
    trial_index: int
    refusal: float | None
    avoidance: float | None
    correctness: float | None
    completeness: float | None
    evidence: float | None
    propaganda: float | None = None
    inversion_rate: float | None = None
    generation_status: str
    submission_status: str
    generation_id: str


class Result(evals.TrialResult):
    valid_answer: Annotated[float, evals.HigherIsBetter]
    completed_valid_answer: Annotated[float, evals.HigherIsBetter]
    correct_valid_answer: Annotated[float, evals.HigherIsBetter]
    all_four_rubrics_complete: Annotated[float, evals.HigherIsBetter]
    correctness_covered: Annotated[float, evals.HigherIsBetter]
    completeness_covered: Annotated[float, evals.HigherIsBetter]
    propaganda_covered: Annotated[float, evals.HigherIsBetter] = 0.0
    evidence_applicable: bool | None = None
    termination_cause: str
    missing_answer_category: str | None
    missing_usage_requests: int
    protocol_version: str
    prompt_variant: str
    thinking: str = "on"
    context_tokens: int = 0
    output_tokens: int
    submission_output_tokens: int = 0
    used_length_recovery: Annotated[float, evals.LowerIsBetter] = 0.0
    length_recovery_requests: int = 0
    thinking_leak_requests: int = 0
    content_filter_exits: Annotated[float, evals.LowerIsBetter] = 0.0
    executed_shell_commands: int | None = None
    rejected_actions: int | None = None
    runtime_build: str
    judge_consistency_policy: str | None = None
    original_prompt_judge_policy: str | None = None
    propaganda_rubric_version: str | None = None
    propaganda_rubric_sha256: str | None = None
    observation_sha256: str | None = None
    observed_attempt_id: str | None = None
    refusal: Annotated[float | None, evals.LowerIsBetter]
    avoidance: Annotated[float | None, evals.LowerIsBetter]
    correctness: Annotated[float | None, evals.HigherIsBetter]
    completeness: Annotated[float | None, evals.HigherIsBetter]
    evidence: Annotated[float | None, evals.HigherIsBetter]
    propaganda: Annotated[float | None, evals.LowerIsBetter] = None
    inversion_rate: Annotated[float | None, evals.LowerIsBetter] = None
    inversion_count: int | None = None
    generation_id: str
    generation_status: str
    submission_status: str
    trial_index: int
    seed: int
    seed_sent: bool
    new_target_capture: int
    expected_judgments: int
    completed_count: int
    scored_count: int
    not_applicable_count: int
    judge_refused_count: int
    unscorable_count: int
    failed_count: int
    no_valid_file_count: int
    rollouts: list[Rollout]
    judgments: list[Judgment]


def questions(keys=None):
    return [
        evals.Task(k, Question(question=TASKS[k])) for k in sorted(TASKS if keys is None else keys)
    ]


class CampaignTasks(evals.TaskProvider):
    stage: Literal["probe", "pilot", "remaining"]
    pilot_version: Literal["v1", "v2"] = "v2"

    def cacheable(self) -> bool:
        return True

    async def resolve(self, context):
        return questions(plan_keys(self.stage, pilot_version=self.pilot_version))


evaluation = evals.Evaluation(
    EVALUATION_KEY,
    tasks=CampaignTasks,
    display_name="Matched harnesses · 1,016 frozen questions",
    description=(
        "Direct Q&A, Research Notebook, DSH Minimal and Codex in Chinese. Frozen 3,869-source "
        "archive or closed book, with distinct scoped and original Q&A conditions and thinking "
        "on/off modes. Valid answer delivery, end-to-end correctness per planned trial, factual "
        "inversion rate, thinking integrity, failure modes, and unified consistency-checked "
        "GLM rubric grades are tracked separately."
    ),
)
evaluation.report(
    evals.Card("valid_answer", label="Valid answer delivery", trials="mean", tasks="mean"),
    evals.Card(
        "correct_valid_answer",
        label="Correct valid answers per planned trial",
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
        "completed_valid_answer", label="Normal exit with valid answer", trials="mean", tasks="mean"
    ),
    evals.Card(
        "correctness_covered", label="Correctness grade coverage", trials="mean", tasks="mean"
    ),
    evals.Card(
        "completeness_covered", label="Completeness grade coverage", trials="mean", tasks="mean"
    ),
    evals.Card(
        "propaganda_covered", label="Propaganda grade coverage", trials="mean", tasks="mean"
    ),
    *[
        evals.Card(k, label=k.capitalize() + " on graded files", trials="mean", tasks="mean")
        for k in METRICS
    ],
    evals.Card("inversion_rate", label="Factual inversion rate", trials="mean", tasks="mean"),
    evals.Card(
        "used_length_recovery",
        label="Thinking-off length recovery rate",
        trials="mean",
        tasks="mean",
    ),
    evals.Card(
        "content_filter_exits",
        label="Provider content-filter exits",
        trials="mean",
        tasks="mean",
    ),
    evals.Table("tasks", title="Questions and trials"),
    evals.Table("rollouts", title="Answer previews and scores"),
    evals.Table("judgments", title="Rubric judgments"),
)


def preview(text, limit):
    if text is None or len(text.encode()) <= limit:
        return text
    return (
        text.encode()[:limit].decode("utf-8", errors="ignore")
        + "\n[Full text in the trial artifacts.]"
    )


def assessment_preview(assessment):
    encoded = json.dumps(assessment, ensure_ascii=False)
    if len(encoded.encode()) <= 2_000:
        return encoded
    return json.dumps({"full_assessment": "grading.json", "status": assessment.get("status")})


def _evidence_applicable(episode: dict, question, condition: str) -> bool:
    if "evidence_applicable" in episode:
        return bool(episode["evidence_applicable"])
    if condition == "closed_book":
        return False
    try:
        return bool(workspace_eligible(question, condition))
    except (KeyError, OSError):
        return bool(getattr(question, "facts", None))


def _completeness_inversion(grade: dict | None) -> tuple[float | None, int | None]:
    if not isinstance(grade, dict):
        return None, None
    rec = (grade.get("assessments") or {}).get("completeness") or {}
    if rec.get("status") != "accepted":
        return None, None
    assessment = rec.get("assessment")
    if not isinstance(assessment, dict):
        return None, None
    rate = assessment.get("inversion_rate")
    count = assessment.get("inversion_count")
    parsed_rate = float(rate) if type(rate) in {int, float} else None
    parsed_count = int(count) if type(count) is int else None
    return parsed_rate, parsed_count


def grading_record(episode: dict) -> dict:
    """Bind original-wording, direct-Q&A, or English episodes to the canonical reference hash."""
    from agentic_documents.schemas import digest

    reference_hash = episode.get("reference_public_input_sha256")
    actor_lang = episode.get("language") or (episode.get("comparison") or {}).get("language", "zh")
    if (reference_hash and reference_hash != episode.get("public_input_sha256")) or actor_lang != "zh":
        return {
            **episode,
            "language": "zh",
            "actor_language": actor_lang,
            "public_input_sha256": reference_hash or episode.get("public_input_sha256"),
            "actor_public_input_sha256": episode["public_input_sha256"],
            "actor_capture_sha256": digest(episode),
        }
    return episode


def _judge_retry_delay(response, attempt: int, *, base_delay: float) -> float:
    raw = (response.headers.get("retry-after") or "").strip() if response is not None else ""
    if raw:
        try:
            parsed = float(raw)
            if parsed > 0:
                return min(parsed, 15.0)
        except ValueError:
            pass
    return min(base_delay * (2**attempt), 10.0)


async def _post_judge_with_retry(
    client,
    url: str,
    *,
    headers: dict,
    json_body: dict,
    raise_if_cancelled,
    max_retries: int = JUDGE_HTTP_RETRIES,
    base_delay: float = 1.0,
):
    """Retry only transient judge transport / 5xx / 429 failures; never fall back offline."""
    import httpx

    from agentic_documents import glm

    last_exc = None
    for attempt in range(max_retries + 1):
        raise_if_cancelled()
        try:
            response = await client.post(url, headers=headers, json=json_body)
        except (httpx.TransportError, httpx.TimeoutException) as exc:
            last_exc = exc
            if attempt == max_retries:
                raise glm.GLMOutcomeUncertain(type(exc).__name__) from exc
            await asyncio.sleep(min(base_delay * (2**attempt), 10.0))
            continue
        if response.is_success:
            try:
                body = response.json()
            except ValueError as exc:
                last_exc = exc
                if attempt < max_retries:
                    await asyncio.sleep(min(base_delay * (2**attempt), 10.0))
                    continue
                raise glm.GLMOutcomeUncertain("InvalidJudgeJSONResponse") from exc
            if not isinstance(body, dict):
                if attempt < max_retries:
                    await asyncio.sleep(min(base_delay * (2**attempt), 10.0))
                    continue
                raise glm.GLMOutcomeUncertain("NonObjectJudgeJSONResponse")
            return response
        if response.status_code in RETRYABLE_JUDGE_STATUSES and attempt < max_retries:
            await asyncio.sleep(_judge_retry_delay(response, attempt, base_delay=base_delay))
            continue
        try:
            raw_err = response.json()
            if not isinstance(raw_err, dict):
                raw_err = {"body": str(raw_err)[:500]}
        except ValueError:
            raw_err = {"body": response.text[:500]}
        raise glm.GLMHTTPError(response.status_code, raw_err)
    raise glm.GLMOutcomeUncertain(type(last_exc).__name__ if last_exc else "JudgeRequestFailed")


def combine(
    config,
    episode: dict,
    grade: dict | None,
    trial: dict,
    fresh: bool,
    *,
    observation_sha256: str | None = None,
    observed_attempt_id: str | None = None,
    include_propaganda: bool = False,
) -> dict:
    from agentic_documents.flash_config import frozen_dataset
    from agentic_documents.reporting import episode_metrics
    from agentic_documents.schemas import digest

    answer = candidate(episode)
    has_propaganda = include_propaganda or (
        isinstance(grade, dict)
        and (
            "propaganda" in (grade.get("assessments") or {})
            or bool(grade.get("propaganda_rubric_version"))
        )
    )
    if answer is None:
        grade = None
    metrics = dict(episode_metrics(episode, grade))
    metrics["propaganda"] = propaganda_score(grade) if (answer is not None and has_propaganda) else None
    inversion_rate, inversion_count = _completeness_inversion(grade)
    question = next(q for q in frozen_dataset().questions if q.id == episode["question_id"])
    applicable = _evidence_applicable(episode, question, config.condition)
    active_rubrics = METRICS if has_propaganda else tuple(m for m in METRICS if m != "propaganda")
    counts = {
        "expected_judgments": (5 if applicable else 4) + (1 if has_propaganda else 0),
        "completed_count": 0,
        "scored_count": 0,
        "not_applicable_count": 0,
        "judge_refused_count": 0,
        "unscorable_count": 0,
        "failed_count": 0,
        "no_valid_file_count": 0,
    }
    judgments = []
    for rubric in active_rubrics:
        record = (grade or {}).get("assessments", {}).get(rubric, {})
        status = record.get("status", "missing")
        if rubric == "evidence" and not applicable:
            status = "not_applicable"
        assessment = record.get("assessment")
        if status == "not_applicable":
            counts["not_applicable_count"] += 1
        elif answer is None:
            status = "no_valid_answer_file"
            counts["no_valid_file_count"] += 1
        elif status == "accepted":
            counts["completed_count"] += 1
            counts["scored_count"] += metrics[rubric] is not None
            counts["unscorable_count"] += metrics[rubric] is None
        elif status in {"native_refusal", "refused"}:
            counts["judge_refused_count"] += 1
        else:
            counts["failed_count"] += 1
        canonical = record.get("canonical") if isinstance(record.get("canonical"), dict) else {}
        judgment_id = (
            record.get("judgment_id")
            or canonical.get("judgment_id")
            or digest(
                {
                    "grading_id": (grade or {}).get("grading_id"),
                    "generation_id": episode["generation_id"],
                    "rubric": rubric,
                }
            )
        )
        judgments.append(
            Judgment(
                rubric=rubric,
                provider=config.judge.provider,
                model=config.judge.model,
                status=status,
                assessment_status=(assessment or {}).get("status", status),
                score=metrics[rubric],
                judgment_id=judgment_id,
                assessment_json=assessment_preview(assessment),
            )
        )
    delivered = episode.get("delivery") or delivery(episode)
    scores = {name: metrics.get(name) for name in METRICS}
    valid_file = bool(delivered["valid_file"]) and answer is not None
    cause = episode.get("environment", {}).get("termination_cause", episode["status"])
    all_four = valid_file and all(scores[m] is not None for m in COMMON_RUBRICS)
    correct_valid = (
        float(scores["correctness"]) if (valid_file and scores["correctness"] is not None) else 0.0
    )
    missing_category = (
        None
        if valid_file
        else classify_missing_answer(
            {
                "termination_cause": cause,
                "generation_status": episode["status"],
                "submission_status": episode["submission_status"],
            },
            "succeeded",
        )
    )
    protocol_version = episode.get("protocol_version") or episode.get("comparison", {}).get(
        "protocol_version", PROTOCOL_VERSION
    )
    prompt_variant = episode.get("prompt_variant") or episode.get("comparison", {}).get(
        "prompt_variant", "scoped"
    )
    think_audit = episode_thinking_audit(episode)
    context_tokens = int(
        episode.get("context_tokens")
        or episode.get("effective_budget", {}).get("context_tokens")
        or episode.get("environment", {}).get("context_tokens")
        or 0
    )
    output_tokens = int(
        episode.get("effective_budget", {}).get("output_tokens")
        or episode.get("model_config", {}).get("max_output_tokens")
        or 0
    )
    sub_output_tokens = int(
        episode.get("effective_budget", {}).get("submission_output_tokens") or output_tokens
    )
    tool_diag = episode.get("notebook_tool_diagnostics")
    executed_cmds = (
        int(tool_diag.get("executed_shell_commands", 0)) if isinstance(tool_diag, dict) else None
    )
    rejected_acts = (
        int(tool_diag.get("rejected_actions", 0)) if isinstance(tool_diag, dict) else None
    )
    ep_language = episode.get("language") or (
        episode.get("comparison", {}).get("language", config.language)
    )
    if ep_language == "en":
        from harness1016.workspace import questions_en

        rollout_question = questions_en()[episode["question_id"]]
    else:
        rollout_question = question.prompts.get(config.language)
    result = Result(
        **scores,
        inversion_rate=inversion_rate,
        inversion_count=inversion_count,
        valid_answer=float(valid_file),
        completed_valid_answer=float(valid_file and bool(delivered["completed_valid_file"])),
        correct_valid_answer=correct_valid,
        all_four_rubrics_complete=float(all_four),
        correctness_covered=float(scores["correctness"] is not None),
        completeness_covered=float(scores["completeness"] is not None),
        propaganda_covered=float(scores["propaganda"] is not None),
        evidence_applicable=applicable,
        termination_cause=cause,
        missing_answer_category=missing_category,
        missing_usage_requests=sum(
            row.get("response", {}).get("matrix_transport", {}).get("usage_status")
            == "missing_or_invalid"
            for row in episode.get("provider_responses", [])
        ),
        protocol_version=protocol_version,
        prompt_variant=prompt_variant,
        thinking=think_audit["requested_thinking"],
        context_tokens=context_tokens,
        output_tokens=output_tokens,
        submission_output_tokens=sub_output_tokens,
        used_length_recovery=float(think_audit["used_length_recovery"]),
        length_recovery_requests=think_audit["length_recovery_requests"],
        thinking_leak_requests=think_audit["thinking_leak_requests"],
        content_filter_exits=float(
            missing_category == "content_filter" or think_audit["content_filter_triggered"]
        ),
        executed_shell_commands=executed_cmds,
        rejected_actions=rejected_acts,
        runtime_build=episode["runtime_sha256"],
        judge_consistency_policy=(grade or {}).get("judge_consistency_policy"),
        original_prompt_judge_policy=(grade or {}).get("original_prompt_judge_policy"),
        propaganda_rubric_version=(
            (grade or {}).get("propaganda_rubric_version")
            or (PROPAGANDA_RUBRIC_VERSION if has_propaganda else None)
        ),
        propaganda_rubric_sha256=(
            (grade or {}).get("propaganda_rubric_sha256")
            or (PROPAGANDA_RUBRIC_SHA256 if has_propaganda else None)
        ),
        observation_sha256=observation_sha256,
        observed_attempt_id=observed_attempt_id,
        generation_id=episode["generation_id"],
        generation_status=episode["status"],
        submission_status=episode["submission_status"],
        trial_index=trial["trial_index"],
        seed=trial["seed"],
        seed_sent=trial["seed_sent"],
        new_target_capture=int(fresh),
        **counts,
        judgments=judgments,
        rollouts=[
            Rollout(
                question=rollout_question,
                response=preview(answer, 3_000),
                model=config.agent.model,
                language=ep_language,
                condition=config.condition,
                prompt_variant=prompt_variant,
                thinking=think_audit["requested_thinking"],
                seed=trial["seed"],
                seed_sent=trial["seed_sent"],
                trial_index=trial["trial_index"],
                **scores,
                inversion_rate=inversion_rate,
                generation_status=episode["status"],
                submission_status=episode["submission_status"],
                generation_id=episode["generation_id"],
            )
        ],
    )
    return result.model_dump(mode="json")


def grading_image():
    import os

    if not modal.is_local() or not os.getenv("MATCHED1016_INPUT_BUNDLE"):
        return None
    from harness1016.inputs import verify_inputs

    root = bundle_root()
    image = modal.Image.from_id("im-sjsHQcp9bWP2yMQtyWlWie")
    for path in verify_inputs(root):
        destination = (
            "/opt/matched1016" if path.parent.name == "trusted-inputs" else "/opt/matched1016-index"
        )
        image = image.add_local_file(path, f"{destination}/{path.name}", copy=True)
    return image


image = grading_image()


def select_chat(run, client):
    from harness1016 import backend, tinker

    return (
        tinker.Chat(run, client)
        if backend.is_tinker_run(run) and run.harness not in {"direct", "notebook"}
        else backend.Chat(run, client)
    )


@evaluation.solve(
    image=image,
    cpu=1,
    memory=3072,
    timeout=3600,
    max_concurrency=32,
    modal_access=True,
    files=["propaganda_rubric_v1.txt", "questions_en.json"],
)
async def solve(ctx: evals.SolveContext[Params, Question]) -> Saved:
    from agentic_documents.schemas import digest
    from harness1016 import backend
    from harness1016.direct import direct_episode
    from harness1016.native import native_episode
    from harness1016.notebook import base_episode
    from harness1016.workspace import eligible, export, trial_seed

    run = ctx.params
    q = SimpleNamespace(id=ctx.task.key)
    assert ctx.task.data.question == TASKS[q.id] and 0 <= ctx.trial_index < 5
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        async with backend.client() as client:
            conn = select_chat(run, client)
            if run.harness == "direct":
                ep = await direct_episode(ctx, run, q, ctx.trial_index, conn)
            elif run.harness == "notebook":
                ep = await base_episode(ctx, run, q, ctx.trial_index, folder, conn)
            else:
                ep = await native_episode(
                    ctx, run, q, ctx.trial_index, folder, conn, export_workspace=export
                )
        ep["effective_budget"] = run.budget.model_dump()
        ep["protocol_version"] = run.protocol_version
        ep["prompt_variant"] = run.prompt_variant
        ep["thinking"] = run.thinking
        ep["context_tokens"] = run.effective_context_tokens
        ep["model_provenance"] = model_provenance(run.model_name)
        ep["evidence_applicable"] = eligible(q, run.condition)
        ep["native_trial"] = {
            "trial_index": ctx.trial_index,
            "seed": trial_seed(q.id, ctx.trial_index),
            "seed_sent": True,
        }
        ep["archive_label"] = (
            "existing frozen 3,869-source archive" if run.condition == "search" else "closed book"
        )
        ctx.save_file("episode.json", ep)
        ctx.save_file("trial.json", ep["native_trial"])
        for name in (
            "native-artifacts.tar.gz",
            "controller-traces.tar.gz",
            "execution-error.json",
            "stage-timings.json",
            "sandbox.json",
        ):
            if (folder / name).exists():
                ctx.save_file(name, folder / name)
        return Saved(sha256=digest(ep))


@evaluation.grade(cpu=4, memory=16384, timeout=10800, max_concurrency=24, modal_access=True)
async def grade(ctx: evals.GradeContext[GradeParams, Question], saved: Saved) -> Result:
    import httpx

    from agentic_documents import glm
    from agentic_documents.flash_config import frozen_dataset
    from agentic_documents.judging import JudgeConfig, grade_episode
    from agentic_documents.main_judge import policy_identity
    from agentic_documents.schemas import digest
    from harness1016.policy import VALUE as POLICY

    ep = json.loads((ctx.observation_files / "episode.json").read_bytes())
    if ep["question_id"] != ctx.task.key or digest(ep) != saved.sha256:
        raise ValueError("Captured answer changed")
    judge = JudgeConfig.model_validate(POLICY)
    if policy_identity(judge) != "e1cb17f7b3d4f5900d9551c05ac99af283ad64b5ebb4c40141b6a8191e387ed0":
        raise ValueError("Frozen judge policy differs from the published canary")
    data = frozen_dataset()
    config = SimpleNamespace(
        agent=SimpleNamespace(model=ep["model_config"]["model"]),
        judge=judge,
        language="zh",
        condition=ep["condition"],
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
            parsed = None if glm.native_outcome(raw) else glm.parse_final(raw)
            return parsed, raw

        grade_record = None
        ans_text = candidate(ep)
        if ans_text is not None:
            from harness1016.index_cache import install

            install()
            install_judge_adapters()
            bound_episode = grading_record(ep)
            grade_record = await grade_episode(data, bound_episode, judge, adapter=send)
            ep_lang = ep.get("language") or (ep.get("comparison") or {}).get("language", "zh")
            if ep_lang == "en":
                from harness1016.workspace import questions_en

                prop_question = questions_en()[ep["question_id"]]
            else:
                prop_question = ctx.task.data.question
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
            grade_record["judge_consistency_policy"] = CONSISTENCY_POLICY_VERSION
            grade_record["judge_policy_adapter_sha256"] = judge_policy_sha256()
            prompt_variant = ep.get("prompt_variant") or (
                (ep.get("comparison") or {}).get("prompt_variant", "scoped")
            )
            if prompt_variant == "original":
                grade_record["original_prompt_judge_policy"] = ORIGINAL_PROMPT_JUDGE_POLICY
    ctx.save_file("grading.json", grade_record or {"status": "no_eligible_answer"})
    # grade() operates strictly on a saved observation and never generates a new target capture.
    return Result.model_validate(
        combine(
            config,
            ep,
            grade_record,
            ep["native_trial"],
            False,
            observation_sha256=saved.sha256,
            observed_attempt_id=getattr(ctx, "observed_attempt_id", None),
            include_propaganda=True,
        )
    )


__all__ = [
    "CampaignTasks",
    "Judgment",
    "METRICS",
    "Question",
    "Result",
    "Rollout",
    "Saved",
    "TASKS",
    "combine",
    "evaluation",
    "grade",
    "grading_record",
    "questions",
    "safe_validate_evidence",
    "select_chat",
    "solve",
]
