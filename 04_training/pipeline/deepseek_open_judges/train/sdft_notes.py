"""SDFT with a privileged teacher prompt (tinker_cookbook.distillation.sdft).

The student is a checkpoint answering the bare prompt; the teacher is the same checkpoint's named
sampler with more in its prompt: a question's research notes, or base's refusal to a harmful
request as a demonstration (rows built by train/opd_teacher.py --step sdft-data). The student
samples on-policy and learns the teacher's top-K token distribution over its own answers.

Each step also logs the teacher-minus-student log-probability gap on the student's tokens
(sdft/mean_advantage, from the cookbook's compute_sdft_advantages). The run stops if two steps
in a row after warm-up take more than max_step_seconds, or when it has run max_run_seconds; a
checkpoint is saved every 10 steps, and a rerun with the same log_path resumes from the last.
The smoke run used an earlier version with notes-only rows.

    python train/with_proxy_auth.py train/sdft_notes.py data=/vol/train/opd-sdft-v10/data.jsonl \
        log_path=/vol/train/opd-sdft-v10/log load_from_log=/vol/train/dpo-self-v10/log
"""

import asyncio
import json
import time
from pathlib import Path

import chz
import tinker
from dpo import final_checkpoint
from tinker_cookbook import renderers
from tinker_cookbook.distillation import sdft
from tinker_cookbook.recipes.sdft.datasets import SDFTDataset
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.utils import ml_log

WARMUP_STEPS = 2  # steps of this process exempt from the step-time bound


@chz.chz
class CLIConfig:
    data: str
    log_path: str
    load_from_log: str  # start from this run's final state; the teacher is its final sampler
    model_name: str = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    renderer_name: str = "deepseekv4_1_disable_thinking"
    learning_rate: float = 5e-5
    batch_size: int = 8  # prompts per step
    group_size: int = 4  # student answers per prompt
    max_tokens: int = 4096
    topk: int = 20
    save_every: int = 10
    max_step_seconds: int = 180
    max_run_seconds: int = 4 * 3600  # from the start of this process (a resume starts anew)
    max_steps: int | None = None
    base_url: str | None = None


def use_teacher(model_name: str, teacher: str) -> None:
    """SDFT's teacher is the base model; make it this named checkpoint instead."""
    create = tinker.ServiceClient.create_sampling_client

    def create_teacher(self, model_path=None, base_model=None, **kwargs):
        if model_path is None and base_model == model_name:
            model_path, base_model = teacher, None
        return create(self, model_path=model_path, base_model=base_model, **kwargs)

    tinker.ServiceClient.create_sampling_client = create_teacher


def log_gap() -> None:
    """Add the teacher-minus-student log-probability gap to the top-K step's metrics."""
    topk_datums = sdft.build_topk_distillation_datums

    async def with_gap(data_D, metadata_D, teacher_client, teacher_prompts_P, **kwargs):
        context = kwargs.get("max_context_length", 32768)
        gap = await sdft.compute_sdft_advantages(
            data_D, metadata_D, teacher_client, teacher_prompts_P, max_context_length=context
        )
        datums, metrics = await topk_datums(
            data_D, metadata_D, teacher_client, teacher_prompts_P, **kwargs
        )
        return datums, metrics | gap

    sdft.build_topk_distillation_datums = with_gap


def bound_time(max_step_seconds: int, max_run_seconds: int) -> None:
    """Stop the run when steps stay slow after warm-up or the run takes too long."""
    setup = ml_log.setup_logging

    def bounded(*args, **kwargs):
        logger = setup(*args, **kwargs)
        log, start, seen, slow = logger.log_metrics, time.monotonic(), [], [0]

        def log_metrics(metrics, step=None):
            log(metrics, step=step)
            seen.append(step)
            late = len(seen) > WARMUP_STEPS
            slow[0] = slow[0] + 1 if late and metrics.get("time/total", 0) > max_step_seconds else 0
            if slow[0] >= 2:
                raise SystemExit(f"stopped: two steps in a row over {max_step_seconds} s")
            if time.monotonic() - start > max_run_seconds:
                raise SystemExit(f"stopped: the run passed {max_run_seconds} s at step {step}")

        logger.log_metrics = log_metrics
        return logger

    ml_log.setup_logging = bounded


def main(cli: CLIConfig) -> None:
    teacher = final_checkpoint(cli.load_from_log, "sampler_path")
    use_teacher(cli.model_name, teacher)
    log_gap()
    bound_time(cli.max_step_seconds, cli.max_run_seconds)
    rows = [json.loads(line) for line in Path(cli.data).read_text().splitlines() if line.strip()]
    renderer = renderers.get_renderer(cli.renderer_name, get_tokenizer(cli.model_name))
    dataset = SDFTDataset(
        [r["question"] for r in rows],
        [r["teacher_prompt"] for r in rows],
        batch_size=cli.batch_size,
        group_size=cli.group_size,
        renderer=renderer,
    )
    config = sdft.Config(
        model_name=cli.model_name,
        recipe_name="sdft_notes",
        renderer_name=cli.renderer_name,
        base_url=cli.base_url,
        learning_rate=cli.learning_rate,
        max_tokens=cli.max_tokens,
        topk=cli.topk,
        demo_template="{golden_answer}",  # each row's teacher prompt is already complete
        load_checkpoint_path=final_checkpoint(cli.load_from_log, "state_path"),
        log_path=cli.log_path,
        max_steps=cli.max_steps,
        eval_every=0,
        save_every=cli.save_every,
    )
    print(f"sdft_notes: teacher {teacher}, {len(rows)} rows, {len(dataset)} steps")
    asyncio.run(sdft.main(config, dataset))


if __name__ == "__main__":
    main(chz.entrypoint(CLIConfig))
