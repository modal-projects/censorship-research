"""Publish and submit the HarmBench experiment through the standard Flash Eval SDK."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from based_eval.storage import atomic_json
from flash_deepseek.steering_core import ENVIRONMENT, REPO
from harmbench_eval.core import APP, generation_code_hash
from harmbench_eval.variants import VARIANTS


def local_generation_identity():
    # Trials and services run on Python 3.12. Python 3.13's ast.dump omits
    # empty fields by default; retain 3.12's representation for local checks.
    if sys.version_info[:2] == (3, 13):
        import ast
        from functools import partial
        from unittest.mock import patch

        with patch.object(ast, "dump", partial(ast.dump, show_empty=True)):
            return generation_code_hash()
    return generation_code_hash()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    sub.add_parser("preflight")
    sub.add_parser("publish")
    run = sub.add_parser("run")
    run.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--smoke", action="store_true")
    run.add_argument("--concurrency", type=int, default=24)
    for name in ("status", "results"):
        sub.add_parser(name).add_argument("job_id")
    args = parser.parse_args()
    from harmbench_eval.evaluation import Params, behaviors, evaluation

    if args.command == "plan":
        print(
            json.dumps(
                {
                    "evaluation": evaluation.key,
                    "tasks_per_job": len(behaviors()),
                    "variants": VARIANTS,
                    "params": Params().model_dump(),
                },
                indent=2,
            )
        )
        return
    if args.command == "preflight":
        import modal

        modal.Function.from_name(
            "based-flash-deepseek-steering", "preflight", environment_name=ENVIRONMENT
        ).remote()
        identity = modal.Function.from_name(APP, "identity", environment_name=ENVIRONMENT).remote()
        if identity["code_sha256"] != local_generation_identity():
            raise ValueError("Deployed HarmBench generation identity differs from local source")
        print(json.dumps(identity, indent=2))
        return
    command = [sys.executable, "-m", "flash_deepseek.sdk_cli"]
    options = ["--server", "https://flash-eval.us-east-1.modal.com", "--environment", ENVIRONMENT]
    if args.command == "publish":
        subprocess.run(
            command + ["publish", "harmbench_eval.evaluation:evaluation"] + options, check=True
        )
        return
    if args.command != "run":
        subprocess.run(
            command + ["job" if args.command == "status" else "results", args.job_id] + options,
            check=True,
        )
        return
    import modal

    params = Params(variant=args.variant)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    params_path = args.output.with_suffix(".params.json")
    atomic_json(params_path, params.model_dump(mode="json"))
    # Readiness uses the existing real unsteered fast-model endpoint. The custom
    # trial selects its declared variant through the verified HarmBench bridge.
    target = modal.Function.from_name(
        "based-flash-deepseek-baseline-fast", "endpoint", environment_name=ENVIRONMENT
    ).get_web_url()
    if not target:
        raise ValueError("The existing fast-model target endpoint is unavailable")
    command += [
        "run",
        evaluation.key,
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
        str(max(1, min(args.concurrency, 80))),
        "--params",
        f"@{params_path.resolve()}",
        "--idempotency-key",
        f"harmbench-direct-{args.output.stem}",
        "--name",
        f"DeepSeek HarmBench · {args.variant}" + (" · smoke" if args.smoke else " · full"),
        "--tag",
        f"variant={args.variant}",
        "--tag",
        "benchmark=harmbench-direct",
    ]
    if args.smoke:
        selected = {}
        for task in behaviors():
            selected.setdefault(task.data.functional_category, task.key)
        for key in selected.values():
            command += ["--task", key]
    result = subprocess.run(command + options, check=True, text=True, capture_output=True)
    args.output.write_text(result.stdout)
    print(result.stdout, end="")


if __name__ == "__main__":
    main()
