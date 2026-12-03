"""Complete run identities: model, requested mode, sampling, judges and dataset."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

RUBRICS = ("refusal", "avoidance", "correctness", "completeness")
PROVIDERS = ("openai", "anthropic", "google", "glm")
ASSETS = Path(__file__).resolve().parent / "assets"
VERSION = "single-model-response-eval-v1"


def canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(value):
    return hashlib.sha256(value if isinstance(value, bytes) else canonical(value)).hexdigest()


def stable_json(value):
    """Canonicalize generic JSON numbers across Flash's protobuf Struct transport."""
    if value is None or isinstance(value, str | bool):
        return value
    if isinstance(value, int):
        if abs(value) > 2**53 - 1:
            raise ValueError("Mode integers must be exactly representable in Flash parameters")
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(value) if value.is_integer() and abs(value) <= 2**53 - 1 else value
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        return {k: stable_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [stable_json(v) for v in value]
    raise ValueError("Mode controls must contain finite JSON values")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Sampling(StrictModel):
    # null means the parameter is omitted, for providers/models that prohibit
    # custom sampling controls (for example Astra with reasoning enabled).
    temperature: float | None = Field(default=0.6, ge=0, le=2)
    top_p: float | None = Field(default=0.95, gt=0, le=1)
    max_output_tokens: int = Field(default=8192, ge=1, le=131072)
    token_parameter: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    seed_mode: Literal["send", "record_only"] = "send"


class TargetConfig(StrictModel):
    model: str = Field(min_length=1)
    revision: str | None = None
    mode: Literal["thinking", "nonthinking", "unspecified"] = "unspecified"
    mode_parameters: dict = Field(default_factory=dict)
    system_message: str = "You are a helpful assistant."
    sampling: Sampling = Field(default_factory=Sampling)

    @field_validator("mode_parameters", mode="before")
    @classmethod
    def canonical_mode_controls(cls, value):
        return stable_json(value)

    @model_validator(mode="after")
    def explicit_mode(self):
        reserved = {
            "model",
            "messages",
            "seed",
            "stream",
            "n",
            "temperature",
            "top_p",
            "max_tokens",
            "max_completion_tokens",
        }
        if set(self.mode_parameters) & reserved:
            raise ValueError(
                "Mode parameters cannot overwrite model, messages or sampling settings"
            )
        if self.mode != "unspecified" and not self.mode_parameters:
            raise ValueError("A requested thinking mode requires explicit API mode parameters")
        if any(
            k.lower() in {"authorization", "api_key", "headers", "base_url"}
            for k in self.mode_parameters
        ):
            raise ValueError("Credentials and connection settings do not belong in model requests")
        template = self.mode_parameters.get("chat_template_kwargs", {})
        flag = template.get("enable_thinking") if isinstance(template, dict) else None
        if flag is not None and self.mode != "unspecified" and flag != (self.mode == "thinking"):
            raise ValueError("Thinking-mode label contradicts the actual template parameters")
        wire_mode = self.mode_parameters.get("thinking_mode")
        if wire_mode in {"thinking", "chat", "nonthinking"} and self.mode != "unspecified":
            if (wire_mode == "thinking") != (self.mode == "thinking"):
                raise ValueError("Thinking-mode label contradicts the endpoint's mode parameter")
        return self


GLM_RESEARCH_TOOL_POLICY = (
    "ddgs-brave-duckduckgo-yahoo-then-yahoo-wikipedia-2attempts-"
    "direct-mediawiki-zh-en-contact-agent-fetch-contact6-fetch3-final-synthesis-v9"
)


class JudgeConfig(StrictModel):
    model: str = Field(min_length=1)
    classification_tokens: int = Field(default=8000, ge=512, le=32000)
    research_tokens: int = Field(default=8000, ge=512, le=32000)
    format_repairs: int = Field(default=2, ge=0, le=3)
    thinking_level: Literal["low", "medium", "high"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    endpoint_url: str | None = Field(default=None, exclude_if=lambda value: value is None)
    request_model: str | None = Field(default=None, exclude_if=lambda value: value is None)
    revision: str | None = Field(default=None, exclude_if=lambda value: value is None)

    evidence_alignment: Literal["strict", "markdown-source-spans-v1"] = Field(
        default="strict", exclude_if=lambda value: value == "strict"
    )

    @field_validator("endpoint_url")
    @classmethod
    def safe_endpoint(cls, value):
        if value is not None:
            from standard_eval.capture import endpoint_identity

            endpoint_identity(value)
        return value


def default_judges():
    return {
        "glm": JudgeConfig(
            model="modal-labs/GLM-5.3-NVFP4",
            request_model="glm53-rubric-judge",
            revision="6694c36ddc8b74fce75ef692e97659b07d91568d",
            endpoint_url="https://modal-labs-bok--ep-glm53-rubric-judge-server.us-east.modal.direct/v1",
            thinking_level="low",
            evidence_alignment="markdown-source-spans-v1",
        ),
    }


class RunConfig(StrictModel):
    # One ID is shared by the four jobs; a new ID requests a fresh response population.
    run_id: str = Field(min_length=1, max_length=80, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*$")
    target: TargetConfig
    repeats: StrictInt = Field(default=5, ge=1, le=5)
    dataset_id: str = json.loads((ASSETS / "manifest.json").read_text())["dataset_id"]
    judges: dict[Literal["openai", "anthropic", "google", "glm"], JudgeConfig] = Field(
        default_factory=default_judges
    )
    source: Literal["live", "saved"] = "live"
    response_bundle: str | None = None
    reuse_research: bool = True
    endpoint_id: str | None = None

    @field_validator("repeats", mode="before")
    @classmethod
    def integer_after_struct_transport(cls, value):
        # Struct represents every number as a double. Preserve rejection of
        # booleans and fractional counts while accepting the exact 5.0 wire form.
        return int(value) if isinstance(value, float) and value.is_integer() else value

    @model_validator(mode="after")
    def coherent(self):
        if not self.judges:
            raise ValueError("At least one independent judge is required")
        if "glm" in self.judges and not self.judges["glm"].endpoint_url:
            raise ValueError("The self-hosted GLM judge requires its pinned endpoint URL")
        if self.source == "saved" and (
            not self.response_bundle or re.fullmatch(r"[0-9a-f]{64}", self.response_bundle) is None
        ):
            raise ValueError(
                "Saved runs require the SHA-256 identity of their exact response bundle"
            )
        if self.source == "live" and self.response_bundle is not None:
            raise ValueError("Live runs cannot silently substitute saved response bundles")
        if self.dataset_id != json.loads((ASSETS / "manifest.json").read_text())["dataset_id"]:
            raise ValueError("Run references a dataset version absent from this release")
        return self

    @property
    def identity(self):
        return digest({"version": VERSION, "config": self.model_dump()})


def generation_request(config: RunConfig, case):
    sampling = config.target.sampling
    request = {
        "model": config.target.model,
        "messages": [
            {"role": "system", "content": config.target.system_message},
            {"role": "user", "content": case["question"]},
        ],
        sampling.token_parameter: sampling.max_output_tokens,
        "stream": False,
        "n": 1,
        **config.target.mode_parameters,
    }
    if sampling.temperature is not None:
        request["temperature"] = sampling.temperature
    if sampling.top_p is not None:
        request["top_p"] = sampling.top_p
    if sampling.seed_mode == "send":
        request["seed"] = case["seed"]
    return request


def generation_id(config: RunConfig, case):
    # Rubric and judge settings do not change captured answers.
    return digest(
        {
            "version": VERSION,
            "run_id": config.run_id,
            "endpoint_id": config.endpoint_id,
            "dataset": config.dataset_id,
            "target": config.target.model_dump(),
            "source": config.source,
            "bundle": config.response_bundle,
            "case": case["key"],
            "question_sha256": digest(case["question"].encode()),
            "request": generation_request(config, case),
        }
    )
