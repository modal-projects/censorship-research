"""A tinker-shaped sampling client on our own SGLang server (glm53/v2th_serving.py), used in place
of Spindle's sampler for the models MEASURE_SGLANG_MODELS names, when MEASURE_SGLANG_APP is set.

Callers keep their code: measure.run.spindle_service() returns a service whose
create_sampling_client[_async](model_path=..., base_model=...) gives this client for a served
model and a normal Spindle client otherwise. `sample(prompt, num_samples, sampling_params)` sends
the renderer's prompt token ids with the same max_tokens, temperature, top_p and stop tokens, and
returns sequences with `.tokens` (ending in the stop token when one was hit) and `.stop_reason`
("stop" or "length"), which the caller parses with the same renderer. The per-request seed is not
sent (the server's SGLang fork cannot honour it).

    MEASURE_SGLANG_APP=based-v2th-glm53-sglang
    MEASURE_SGLANG_MODELS='{"base": null, "tinker://<run>:train:0/sampler_weights/final":
                            {"name": "v2th-refresh", "run": "<run>:train:0"}}'
"""

import json
import os
from dataclasses import dataclass

APP = os.environ.get("MEASURE_SGLANG_APP", "")
MODELS = json.loads(os.environ.get("MEASURE_SGLANG_MODELS") or "{}")


def served(model_path: str | None) -> bool:
    return bool(APP) and (model_path or "base") in MODELS


@dataclass
class Sequence:
    tokens: list
    stop_reason: str


@dataclass
class Result:
    sequences: list


class SGLangSamplingClient:
    def __init__(self, model_path: str | None):
        import modal

        self.lora = MODELS[model_path or "base"]
        self.server = modal.Cls.from_name(APP, "GLMServer", environment_name="MODAL_ENV_NAME")()

    async def _generate(self, request: dict) -> dict:
        """The server call, retried for about 15 minutes (30 s, 60 s, ... apart): a replica that lost
        its SGLang process fails fast and ends itself, and Modal sends the retry to another one."""
        import asyncio

        for attempt in range(7):
            try:
                return await self.server.generate.remote.aio(request)
            except Exception as error:  # noqa: BLE001 - retried, then raised to the caller
                if attempt == 6:
                    raise
                print(f"server call failed ({type(error).__name__}); retry {attempt + 1}", flush=True)
                await asyncio.sleep(30 * (attempt + 1))

    async def sample(self, prompt=None, num_samples=1, sampling_params=None, **kwargs):
        stop = list(sampling_params.stop or [])
        assert all(isinstance(s, int) for s in stop), "stop sequences must be token ids"
        out = await self._generate(
            {
                "input_ids": prompt.to_ints(),
                "n": num_samples,
                "max_new_tokens": sampling_params.max_tokens,
                "temperature": sampling_params.temperature,
                "top_p": sampling_params.top_p,
                "stop_token_ids": stop,
                "lora": self.lora,
            }
        )
        return Result([Sequence(s["tokens"], s["stop_reason"]) for s in out["sequences"]])

    sample_async = sample


class Service:
    """Spindle's service client, with served models answered by the SGLang server."""

    def __init__(self, spindle):
        self.spindle = spindle

    def _client(self, model_path, base_model):
        if served(model_path):
            return SGLangSamplingClient(model_path)
        return None

    async def create_sampling_client(self, model_path=None, base_model=None, **kwargs):
        client = self._client(model_path, base_model)
        if client is not None:
            return client
        made = self.spindle.create_sampling_client(model_path=model_path, base_model=base_model, **kwargs)
        return await made if hasattr(made, "__await__") else made

    async def create_sampling_client_async(self, model_path=None, base_model=None, **kwargs):
        client = self._client(model_path, base_model)
        if client is not None:
            return client
        return await self.spindle.create_sampling_client_async(
            model_path=model_path, base_model=base_model, **kwargs
        )

    def __getattr__(self, name):
        return getattr(self.spindle, name)
