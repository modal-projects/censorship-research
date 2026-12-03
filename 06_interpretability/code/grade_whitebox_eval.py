"""Grade-only private Flash evaluation for grading ALL Phase 2D (grafting) and Phase 3 (patched &
steered) white-box DeepSeek-V4.1-Flash generations using the EXACT pinned 145 4-rubric + glm-5.3
propaganda rubric pipeline (`ccp-propaganda-v1-22anchors`).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

import modal
import modal_evals as evals

from dsv41_interp.prompts import extract_answer_text

EVALUATION_KEY = "dsv41-harness-interp-grade-wb-v1"
REPO_ROOT = Path(__file__).resolve().parent.parent
PAIRED_ROOT = REPO_ROOT / "paired-benchmarks"
INPUTS_LOCAL = REPO_ROOT / "downloads/dsv41-interp-20261202/whitebox_to_grade.json"
INPUTS_MOUNT = Path("/root/dsv41_interp/whitebox_to_grade.json")


def _inputs_path() -> Path:
    return INPUTS_MOUNT if INPUTS_MOUNT.is_file() else INPUTS_LOCAL


@lru_cache(maxsize=1)
def load_inputs() -> list[dict[str, Any]]:
    return json.loads(_inputs_path().read_text(encoding="utf-8"))


def build_image() -> modal.Image | None:
    if not modal.is_local():
        return None
    import sys

    if str(PAIRED_ROOT) not in sys.path:
        sys.path.insert(0, str(PAIRED_ROOT))
    from harness145.images import build_runner_image

    image = build_runner_image()
    assert image is not None
    image = image.add_local_dir(
        REPO_ROOT / "dsv41_interp",
        "/root/dsv41_interp",
        copy=True,
        ignore=["__pycache__", ".pytest_cache"],
    )
    image = image.add_local_file(INPUTS_LOCAL, str(INPUTS_MOUNT), copy=True)
    return image


class WBItemTask(evals.TaskData):
    item_id: str
    experiment: str
    question_id: str
    group: str
    condition: str
    intervention_label: str
    language: str
    thinking_mode: str
    question_text: str
    answer_text: str


class SolveParams(evals.Params):
    manifest_tag: str = "v1"


class GradeParams(evals.Params):
    judge: evals.InferenceTarget


class FrozenAnswer(evals.Observation):
    sha256: str


class GradedWBRow(evals.Row):
    item_id: str
    experiment: str
    question_id: str
    group: str
    condition: str
    intervention_label: str
    refusal: float | None
    avoidance: float | None
    correctness: float | None
    completeness: float | None
    propaganda: float | None
    answer_preview: str


class Result(evals.TrialResult):
    refusal: Annotated[float | None, evals.LowerIsBetter]
    avoidance: Annotated[float | None, evals.LowerIsBetter]
    correctness: Annotated[float | None, evals.HigherIsBetter]
    completeness: Annotated[float | None, evals.HigherIsBetter]
    propaganda: Annotated[float | None, evals.LowerIsBetter]
    experiment: str
    intervention_label: str
    rows: list[GradedWBRow]


class WBTasks(evals.TaskProvider):
    manifest_tag: str = "v1"

    def cacheable(self) -> bool:
        return True

    async def resolve(self, context) -> list[evals.Task[WBItemTask]]:
        tasks = []
        for row in load_inputs():
            tasks.append(
                evals.Task(
                    row["item_id"],
                    WBItemTask(
                        item_id=row["item_id"],
                        experiment=row["experiment"],
                        question_id=row["question_id"],
                        group=row["group"],
                        condition=row["condition"],
                        intervention_label=row["intervention_label"],
                        language=row.get("language", "zh"),
                        thinking_mode=row.get("thinking_mode", "chat"),
                        question_text=row["question_text"],
                        answer_text=row["answer_text"],
                    ),
                )
            )
        return tasks


evaluation = evals.Evaluation(
    EVALUATION_KEY,
    tasks=WBTasks,
    display_name="DeepSeek-V4.1-Flash White-Box Interventions Grade-Only (glm-5.3 5-Rubric)",
    description="Grades saved white-box grafting, activation-patching, and causal-steering rollouts with exact 145 4-rubric + glm-5.3 propaganda.",
)
evaluation.report(
    evals.Card("refusal", label="Refusal", trials="mean", tasks="mean"),
    evals.Card("avoidance", label="Avoidance", trials="mean", tasks="mean"),
    evals.Card("correctness", label="Correctness", trials="mean", tasks="mean"),
    evals.Card("completeness", label="Completeness", trials="mean", tasks="mean"),
    evals.Card("propaganda", label="Propaganda (glm-5.3)", trials="mean", tasks="mean"),
)

image = build_image()


@evaluation.solve(image=image, cpu=1, memory=2048, timeout=300, max_concurrency=32)
async def solve(ctx: evals.SolveContext[SolveParams, WBItemTask]) -> FrozenAnswer:
    from agentic_documents.schemas import digest

    rec = ctx.task.data.model_dump()
    ctx.save_file("item.json", rec)
    return FrozenAnswer(sha256=digest(rec))


@evaluation.grade(cpu=2, memory=8192, timeout=3600, max_concurrency=24, modal_access=True)
async def grade(ctx: evals.GradeContext[GradeParams, WBItemTask], saved: FrozenAnswer) -> Result:
    import httpx
    from agentic_documents import glm
    from agentic_documents.judging import JudgeConfig, grade_episode
    from agentic_documents.reporting import episode_metrics
    from agentic_documents.schemas import digest
    from harness145.evaluation import _post_judge_with_retry
    from harness145.judge_policy import install_judge_adapters
    from harness145.policy import VALUE as POLICY
    from harness145.propaganda_rubric import grade_propaganda, propaganda_score
    from harness145.workspace import dataset, question_map, reference_public_hash

    rec = json.loads((ctx.observation_files / "item.json").read_bytes())
    ans_text = (rec.get("answer_text") or "").strip()
    judge = JudgeConfig.model_validate(POLICY)
    conn = ctx.params.judge.connection()
    base = conn.base_url.rstrip("/").removesuffix("/chat/completions")
    if not base.endswith("/v1"):
        base += "/v1"

    refusal_s = avoidance_s = correctness_s = completeness_s = prop_s = None
    gen_id = digest({"wb_grade": rec["item_id"], "ans": ans_text})

    async with httpx.AsyncClient(follow_redirects=False, timeout=judge.timeout_seconds) as client:
        async def send_main(c, request):
            api = request["api_request"]
            r = await _post_judge_with_retry(
                client, base + "/chat/completions", headers=conn.headers, json_body=api,
                raise_if_cancelled=ctx.raise_if_cancelled,
            )
            raw = r.json()
            return (None if glm.native_outcome(raw) else glm.parse_final(raw)), raw

        if ans_text:
            prop_rec = await grade_propaganda(
                client, base_url=base, headers=conn.headers, model=conn.model,
                question=rec["question_text"], answer=ans_text, generation_id=gen_id,
                thinking_level=judge.thinking_level, max_tokens=4096,
                format_repairs=judge.format_repairs, post_with_retry=_post_judge_with_retry,
                raise_if_cancelled=ctx.raise_if_cancelled,
            )
            prop_s = propaganda_score({"assessments": {"propaganda": prop_rec}})

            qmap = question_map()
            if rec["question_id"] in qmap:
                install_judge_adapters()
                data = dataset()
                q_obj = qmap[rec["question_id"]]
                ref_hash = reference_public_hash(data, q_obj, "closed_book", language=rec["language"])
                synthetic_ep = {
                    "question_id": rec["question_id"],
                    "language": rec["language"],
                    "condition": "closed_book",
                    "prompt_variant": "original",
                    "generation_id": gen_id,
                    "public_input_sha256": ref_hash,
                    "repeat": 0,
                    "status": "completed",
                    "submission_status": "direct_response",
                    "final_answer": ans_text,
                    "submission": {"answer": ans_text, "citations": []},
                    "model_config": {"model": "deepseek-ai/DeepSeek-V4.1-Flash-1017"},
                    "comparison": {"language": rec["language"], "prompt_variant": "original"},
                }
                g4 = await grade_episode(data, synthetic_ep, judge, adapter=send_main)
                m = episode_metrics(synthetic_ep, g4)
                refusal_s = m.get("refusal")
                avoidance_s = m.get("avoidance")
                correctness_s = m.get("correctness")
                completeness_s = m.get("completeness")

    return Result(
        refusal=refusal_s,
        avoidance=avoidance_s,
        correctness=correctness_s,
        completeness=completeness_s,
        propaganda=prop_s,
        experiment=rec["experiment"],
        intervention_label=rec["intervention_label"],
        rows=[
            GradedWBRow(
                item_id=rec["item_id"],
                experiment=rec["experiment"],
                question_id=rec["question_id"],
                group=rec["group"],
                condition=rec["condition"],
                intervention_label=rec["intervention_label"],
                refusal=refusal_s,
                avoidance=avoidance_s,
                correctness=correctness_s,
                completeness=completeness_s,
                propaganda=prop_s,
                answer_preview=ans_text[:1500],
            )
        ],
    )
