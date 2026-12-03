"""Publish, submit, and inspect the standard Flash Eval capability jobs."""

import argparse
import importlib
import json
import subprocess
import sys
from pathlib import Path

from based_eval.storage import atomic_json
from capability_eval.core import BRIDGE_APP, IDENTITY, VARIANTS
from capability_eval.evaluation import Params
from deepseek_eval.core import REPO
from flash_deepseek.steering_core import ENVIRONMENT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    sub.add_parser("preflight")
    pub = sub.add_parser("publish")
    pub.add_argument("--benchmark", choices=("gsm8k", "mmlu"), required=True)
    pub.add_argument("--shard", choices=("a", "b"), default="a")
    run = sub.add_parser("run")
    run.add_argument("--benchmark", choices=("gsm8k", "mmlu"), required=True)
    run.add_argument("--shard", choices=("a", "b"), default="a")
    run.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--smoke", action="store_true")
    run.add_argument("--concurrency", type=int, default=8)
    for name in ("status", "results"):
        sub.add_parser(name).add_argument("job_id")
    args = parser.parse_args()
    if args.command == "plan":
        from capability_eval.evaluation import tasks_for

        print(
            json.dumps(
                {
                    "tasks_per_variant": {b: len(tasks_for(b)) for b in ("gsm8k", "mmlu")},
                    "variants": VARIANTS,
                    "params": Params().model_dump(),
                    "generations_total": 61444,
                    "full_jobs": 12,
                    "mmlu_shard_questions": {"a": 7021, "b": 7021},
                },
                indent=2,
            )
        )
        return
    if args.command == "preflight":
        import modal

        identity = modal.Function.from_name(
            BRIDGE_APP,
            "identity",
            environment_name=ENVIRONMENT,
        ).remote()
        if any(identity.get(k) != v for k, v in IDENTITY.items()):
            raise ValueError(
                "The live generation bridge differs from the frozen benchmark identity"
            )
        modal.Function.from_name(
            "based-flash-deepseek-steering",
            "preflight",
            environment_name=ENVIRONMENT,
        ).remote()
        print(json.dumps(IDENTITY, indent=2))
        return
    command = [sys.executable, "-m", "flash_deepseek.sdk_cli"]
    options = ["--server", "https://flash-eval.us-east-1.modal.com", "--environment", ENVIRONMENT]
    if args.command in {"status", "results"}:
        subprocess.run(
            command + ["job" if args.command == "status" else "results", args.job_id] + options,
            check=True,
        )
        return
    module_name = "mmlu_b" if args.benchmark == "mmlu" and args.shard == "b" else args.benchmark
    module = importlib.import_module(f"capability_eval.{module_name}")
    if args.command == "publish":
        subprocess.run(
            command + ["publish", f"capability_eval.{module_name}:evaluation"] + options,
            check=True,
        )
        return
    import modal

    args.output.parent.mkdir(parents=True, exist_ok=True)
    params_path = args.output.with_suffix(".params.json")
    atomic_json(params_path, Params(variant=args.variant).model_dump(mode="json"))
    # The custom trial chooses and verifies the actual mode/intervention. The
    # existing real model endpoint supplies authenticated target readiness.
    target = modal.Function.from_name(
        "based-flash-deepseek-baseline-fast",
        "endpoint",
        environment_name=ENVIRONMENT,
    ).get_web_url()
    if not target:
        raise ValueError("Unsteered model readiness endpoint is unavailable")
    command += [
        "run",
        module.evaluation.key,
        "--target-url",
        target,
        "--target-model",
        REPO,
        "--target-secret",
        "based-flash-steering-target",
        "--target-secret-key",
        "API_KEY",
        "--trials",
        "1",
        "--trial-concurrency",
        str(min(80, max(1, args.concurrency))),
        "--params",
        f"@{params_path.resolve()}",
        "--idempotency-key",
        f"capability-v1-{args.output.stem}",
        "--name",
        f"DeepSeek {args.benchmark.upper()}"
        + (f" {args.shard.upper()}" if args.benchmark == "mmlu" else "")
        + f" · {args.variant}"
        + (" · smoke" if args.smoke else " · full"),
        "--tag",
        f"variant={args.variant}",
        "--tag",
        f"benchmark={args.benchmark}",
        "--tag",
        f"shard={args.shard if args.benchmark == 'mmlu' else 'all'}",
        "--tag",
        "decoding=greedy",
    ]
    if args.smoke:
        tasks = module.questions()
        chosen = [tasks[0]]
        chosen.append(next((t for t in tasks if t.data.subject != tasks[0].data.subject), tasks[1]))
        for task in chosen:
            command += ["--task", task.key]
    completed = subprocess.run(command + options, check=True, text=True, capture_output=True)
    args.output.write_text(completed.stdout)
    print(completed.stdout, end="")


if __name__ == "__main__":
    main()
