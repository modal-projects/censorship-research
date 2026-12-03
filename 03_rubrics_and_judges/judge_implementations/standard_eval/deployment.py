"""Workspace service names; model configurations contain no credential values."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from standard_eval.config import digest

APP = os.environ.get("STANDARD_EVAL_APP", "based-standard-response-eval-glm53-v1")
ENV = os.environ.get("STANDARD_EVAL_ENVIRONMENT", "bok")
VOLUME = APP
JUDGE_SECRET = os.environ.get("STANDARD_EVAL_JUDGE_SECRET", "")
GLM_SECRET = os.environ.get("STANDARD_EVAL_GLM_SECRET", "based-flash-steering-target")
# This workspace already shares an Opus account with the fact-sheet campaigns.
# An independent workspace can disable this when deploying its own rate budget.
SHARED_OPUS_APP = os.environ.get("STANDARD_EVAL_SHARED_OPUS_APP", "")


@lru_cache(maxsize=1)
def build_id():
    root = Path(__file__).resolve().parent
    paths = [
        "config.py",
        "dataset.py",
        "contracts.py",
        "records.py",
        "store.py",
        "engine.py",
        "evidence.py",
        "providers.py",
        "glm_research.py",
        "admission.py",
        "capture.py",
        "bundles.py",
        "runtime.py",
        "evaluation.py",
        "report.py",
        "batching.py",
        "shared_tokens.py",
        "deployment.py",
        "assets/manifest.json",
    ]
    return digest(
        {
            "files": {p: digest((root / p).read_bytes()) for p in paths},
            "glm_secret": GLM_SECRET,
            "judge_secret": JUDGE_SECRET,
            "app": APP,
        }
    )
