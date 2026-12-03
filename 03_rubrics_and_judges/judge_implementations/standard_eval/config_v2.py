"""Run parameters for platform-owned trials; repetition is a job setting."""

from __future__ import annotations

import json
from typing import Literal

from pydantic import Field, model_validator

from standard_eval.config import (
    ASSETS,
    JudgeConfig,
    StrictModel,
    TargetConfig,
    default_judges,
    digest,
)
from standard_eval.config import (
    RunConfig as LegacyRunConfig,
)


class RunConfig(StrictModel):
    run_id: str = Field(min_length=1, max_length=80, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*$")
    target: TargetConfig
    dataset_id: str = json.loads((ASSETS / "manifest.json").read_text())["dataset_id"]
    judges: dict[Literal["openai", "anthropic", "google", "glm"], JudgeConfig] = Field(
        default_factory=default_judges
    )
    source: Literal["live", "saved"] = "live"
    response_bundle: str | None = None
    reuse_research: bool = True
    endpoint_id: str | None = None

    @model_validator(mode="after")
    def coherent(self):
        # Source validation uses this checkout's dataset. The submission client
        # verifies the selected release's dataset; its runner validates it again.
        LegacyRunConfig.model_validate(
            {
                **self.model_dump(),
                "dataset_id": LegacyRunConfig.model_fields["dataset_id"].default,
            }
        )
        return self

    @property
    def identity(self):
        return digest(
            {"version": "response-rubric-suite-single-agent-v2", "config": self.model_dump()}
        )
