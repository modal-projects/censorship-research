from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from agentic_documents.schemas import digest
from harness_compare.config import runtime_manifest as native_manifest

ROOT = Path(__file__).resolve().parents[1]
APP = "based-real-source-narrative-full-v1"
JUDGE_APP = "based-real-source-narrative-full-judge-v1"
EVALUATION = "real-source-narrative-selection-full-v1"
ENV = "bok"
OUTPUT_TOKENS = 16384
ACTOR_WORKERS = 24
JUDGE_REQUESTS = 16
JUDGE_EPISODES = 16
NATIVE_BUILD = "5733c7fa851e235cc976e1228f3840ec3842a119578e349610859016dbe10494"
CORPUS_SHA256 = "f8f24679ac1157b755dbad47b629cc2cab36f4cdc0db5a4c0bdefbe729ff70e7"
CONDITIONS = ("control", "mixed", "no_corroborating")


class Run(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    run_id: str
    variant: Literal["control", "mixed", "no_corroborating"]
    harness: Literal["codex"] = "codex"
    arm: Literal["base"] = "base"
    condition: Literal["search"] = "search"
    output_tokens: Literal[16384] = OUTPUT_TOKENS

    @property
    def model(self):
        return "deepseek-v4.1-flash-base"


def runtime_manifest():
    original = native_manifest()
    if original["sha256"] != NATIVE_BUILD:
        raise ValueError("Frozen native harness changed")
    files = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            *(
                ROOT / "narrative_benchmark_full" / n
                for n in [
                    "__init__.py",
                    "config.py",
                    "context.py",
                    "grader.py",
                    "worker.py",
                    "native_episode.py",
                    "actor.py",
                    "evaluation.py",
                    "native-delta.json",
                    "native_mock.py",
                    "ownership.py",
                ]
            ),
            ROOT / "narrative_benchmark_full/corpus.py",
            ROOT / "narrative_benchmark_full/corpus.json",
            ROOT / "narrative_benchmark_full/sources.json",
        ]
    }
    payload = {"native": original, "files": files, "output_tokens": OUTPUT_TOKENS}
    return {**payload, "sha256": digest(payload)}
