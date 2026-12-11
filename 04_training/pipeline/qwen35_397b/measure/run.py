"""Sample a model through Spindle and grade its answers on the measure eval sets.

measure/README.md states the sets, the grading rules and the base-versus-checkpoint comparison.
Jobs run in environment MODAL_ENV_NAME and write to based-answers:/measure/<name>/; a rerun resumes.
Run from the repository root:
    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME -m measure.run
    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME -m measure.run \
        --checkpoint tinker://<run>/sampler_weights/<name> --compare-with DeepSeek-V4.1-Flash-1017

Spindle credentials: MEASURE_SPINDLE_SECRET names one or more Modal secrets ("name@environment",
comma separated) that together hold TINKER_API_KEY, MODAL_PROXY_TOKEN_ID and
MODAL_PROXY_TOKEN_SECRET; without it, those three variables are taken from your shell. Judge
keys: BASED_ANSWER_SECRETS, as in answers/run.py.
"""

import asyncio
import hashlib
import json
import os
import re
import subprocess
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import modal

from measure import report, sealed
from measure import sets as eval_sets

# The model under test. MEASURE_MODEL picks a row (default deepseek); it travels to the container in
# the image environment below, so every module that imports these names sees the same model.
MODELS = {
    "deepseek": {
        "base_model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "name": "DeepSeek-V4.1-Flash-1017",
        "renderer": "deepseekv4_1_disable_thinking",
        "thinking_renderer": "deepseekv4_1",  # thinking mode, high reasoning effort (HF default)
    },
    # Kimi K2.6 on Spindle, with train/kimi_renderers.py: the cookbook's K2.6 renderers without
    # Kimi's default system prompt, which K2.6's own chat template no longer adds.
    "kimi-k26": {
        "base_model": "moonshotai/Kimi-K2.6",
        "name": "Kimi-K2.6",
        "renderer": "kimi_k26_hf_disable_thinking",  # empty <think></think> prefill
        "thinking_renderer": "kimi_k26_hf",  # open <think> prefill (the HF default)
    },
    # GLM-5.3 on Spindle (tinker-cookbook 0.6.1's glm5_3 renderers). Its HF chat template has no
    # thinking-off mode: every generation prompt ends with an open <think>, and only the
    # reasoning effort (low, high, max; default max) changes (glm53/setup_check.py). RECIPE.md's
    # amendment of 2026-11-13: "thinking off" is then the lowest official reasoning effort, and
    # judges see only the final answer. Both modes reason, so both get the reasoning-mode checks.
    "glm53": {
        "base_model": "zai-org/GLM-5.3",
        "name": "GLM-5.3",
        "renderer": "glm5_3_low_reasoning",  # "thinking off": reasoning effort low
        "thinking_renderer": "glm5_3_max_reasoning",  # the HF default (reasoning effort max)
        # Recipe cap rule (2026-11-14): a cap goes up when more than about 3% of
        # base answers hit it. At 8,192, 30% of base eval_dodged answers at max effort were cut.
        "thinking_max_tokens": 32768,
        # Task tests (nous/tasks_eval.py): at 8,192 (off) 14% and at 16,384 (on) 60% of base
        # task-test answers were cut inside the reasoning.
        "task_max_tokens": {"off": 32768, "on": 65536},
    },
    # GLM 5.4 on Spindle's GLM54_DEPLOYMENT_NAME deployment. Its tokenizer.json is
    # byte-identical to GLM-5.3's and its chat template renders text chats exactly as GLM-5.3's
    # (glm54/setup_check.py::template), so the GLM-5.3 renderers serve unchanged; the deployment's
    # model names are mapped to the GLM-5.3 tokenizer in train/glm_renderers.py. The server URL comes
    # from BASED_SPINDLE_URL (glm54/env.sh). Thinking off is the closed empty block (version 3's form);
    # MEASURE_OFF_RENDERER may override it as for GLM-5.3.
    "glm54": {
        "base_model": os.environ.get("GLM54_BASE_MODEL") or "GLM54_MODEL_VARIANT_256K",
        "name": "GLM-5.4",
        "renderer": "glm5_3_low_empty_think",
        "thinking_renderer": "glm5_3_max_reasoning",
        # caps (glm54/README.md: set by the length pilot, exported by glm54/env.sh): thinking-on
        # political answers, task answers (thinking on: minus the prompt), thinking-off political
        # answers; the 64k pool holds 65,536 tokens with the prompt
        "thinking_max_tokens": int(os.environ.get("GLM54_CAP_ON") or 32768),
        "task_max_tokens": {
            "off": int(os.environ.get("GLM54_CAP_TASK_OFF") or 32768),
            "on": int(os.environ.get("GLM54_CAP_TASK_ON") or 32768),
        },
        "off_max_tokens": int(os.environ.get("GLM54_CAP_OFF") or 4096),
    },
    # Qwen3.5-397B-A17B on Spindle's production deployment (qwen35/README.md), with tinker-cookbook 0.6.1's
    # own renderers (checked token for token against the chat template, qwen35/setup_check.py). It has
    # a real thinking-off switch, as K2.6: the thinking-off prompt ends with the closed empty block
    # <think>\n\n</think>\n\n; thinking on is the template default (reasoning effort xhigh, open
    # <think>). Caps come from the length pilot (qwen35/env.sh exports them): thinking-on political
    # answers, task answers per mode (thinking on: minus the prompt), thinking-off political answers.
    "qwen35": {
        "base_model": "Qwen/Qwen3.5-397B-A17B",
        "name": "Qwen3.5-397B-A17B",
        "renderer": "qwen3_5_disable_thinking",
        "thinking_renderer": "qwen3_5",
        "thinking_max_tokens": int(os.environ.get("QWEN35_CAP_ON") or 16384),
        "task_max_tokens": {
            "off": int(os.environ.get("QWEN35_CAP_TASK_OFF") or 8192),
            "on": int(os.environ.get("QWEN35_CAP_TASK_ON") or 32768),
        },
        "off_max_tokens": int(os.environ.get("QWEN35_CAP_OFF") or 4096),
    },
}
# Model keys that share GLM-5.3's template handling (every mode opens a think block).
GLM_KEYS = ("glm53", "glm54")
MODEL_KEY = os.environ.get("MEASURE_MODEL", "deepseek")
BASE_MODEL = MODELS[MODEL_KEY]["base_model"]
BASE_NAME = MODELS[MODEL_KEY]["name"]
# MEASURE_OFF_RENDERER replaces the model's thinking-off renderer everywhere (sampling, scoring, the
# safety search, task requests): GLM-5.3 version 3 sets glm5_3_low_empty_think (glm53/v3/README.md).
RENDERER = os.environ.get("MEASURE_OFF_RENDERER") or MODELS[MODEL_KEY]["renderer"]
THINKING_RENDERER = MODELS[MODEL_KEY]["thinking_renderer"]
# reasoning plus answer; the judges see only the answer
THINKING_MAX_TOKENS = MODELS[MODEL_KEY].get("thinking_max_tokens", 8192)
TASK_MAX_TOKENS = MODELS[MODEL_KEY].get("task_max_tokens", {"off": 8192, "on": 16384})


def request_timeout(max_tokens: int) -> int:
    """Seconds one sampling request may take: an hour, or longer for long caps (a GLM-5.3 request
    decodes about 10 tokens/s when its sampler is full). MEASURE_REQUEST_TIMEOUT overrides it (K2.6
    version 3's task fills, 2026-11-27; qwen35's round data)."""
    override = os.environ.get("MEASURE_REQUEST_TIMEOUT", "")
    return int(override) if override else max(3600, max_tokens // 5)


if MODEL_KEY == "kimi-k26" and not modal.is_local():  # the container registers the renderers
    try:
        import train.kimi_renderers  # noqa: F401
    except ImportError:  # an image without tinker-cookbook (e.g. IFEval scoring) renders nothing
        pass
if MODEL_KEY in GLM_KEYS and not modal.is_local():  # glm5_3_empty_think, the pilot's option B
    try:
        import train.glm_renderers  # noqa: F401
    except ImportError:
        pass
# BASED_SPINDLE_URL points a run at another Spindle deployment (GLM 5.4: GLM54_DEPLOYMENT_NAME);
# it travels to the container in the image environment below.
SPINDLE_URL = os.environ.get("BASED_SPINDLE_URL") or "https://TRAINING_SERVICE_HOST"
if MODEL_KEY == "qwen35":  # Spindle production only: a shell that sourced glm54/env.sh must not redirect it
    SPINDLE_URL = "https://TRAINING_SERVICE_HOST"
# Qwen3.5 only (qwen35/README.md amendment 7): QWEN35_SAMPLING=k20 on a command's own line samples
# that run at the model's shipped sampling (generation_config.json of Qwen3.5-397B-A17B: temperature
# 0.6, top_k 20, top_p 0.95). In this line it is the sampling of every training-side answer and of
# every gate part (qwen35/README.md). Never set in qwen35/env.sh; the name `k20` and the stage keys
# ending in -k20 name this sampling. Empty: temperature 1.0 over the whole distribution.
SAMPLING_NAME = os.environ.get("QWEN35_SAMPLING", "")
if SAMPLING_NAME not in ("", "k20"):
    raise SystemExit(f"QWEN35_SAMPLING must be empty or k20 (got {SAMPLING_NAME!r})")
if SAMPLING_NAME and MODEL_KEY != "qwen35":
    raise SystemExit("QWEN35_SAMPLING is for MEASURE_MODEL=qwen35 only")
SAMPLING_CUT = {"temperature": 0.6, "top_p": 0.95, "top_k": 20} if SAMPLING_NAME == "k20" else {}
# Qwen3.5 only (qwen35/README.md amendment 11, point 2): QWEN35_PRIVATE_SAMPLER=<our app> on a
# command's own line sends the training-side sampling of rounds r11 to r29, the scoring runs with a -p key and
# the GLM part's -p-off sets to our own server (train/private_sampler.py; every run but the GLM part's needs
# QWEN35_SAMPLING=k20, checked per run in server_for). Unset: nothing below changes and the module is not imported.
PRIVATE_SAMPLER = os.environ.get("QWEN35_PRIVATE_SAMPLER", "").strip().rstrip("/")
if PRIVATE_SAMPLER:  # our own server for Qwen3.5-397B: Modal function calls
    from train import private_sampler as _private

    _private.check_switch(MODEL_KEY, SAMPLING_NAME)
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "max_tokens": MODELS[MODEL_KEY].get("off_max_tokens", 4096), **SAMPLING_CUT}


def check_sampling_name(name: str, sampling: dict | None) -> None:
    """Qwen3.5 (amendment 7): a run sampled with the cut has `k20` in its name, or is training data
    of a round r11 to r29 (names starting qwen35-v3- that hold the round's number); a run with
    `k20` in its name, and such round data, must be sampled with the cut. So a gate run at the
    standard sampling can never hold cut answers, and the other way round. Qwen3.5-397B: the bootstrap
    step's runs (glm53/v2_stage_a.py: qwen35-v2-anchor-off, qwen35-v2-pilot-*, qwen35-v2-closed,
    -notes, -closed2, -notes2; glm53/run.py::safety: qwen35-safety) are training data too: they need
    the shipped sampling, and their names are accepted with it."""
    if MODEL_KEY != "qwen35":
        return
    got = sampling or {}
    # exactly the shipped values, the temperature too
    cut = got.get("top_k") == 20 and got.get("top_p") == 0.95 and got.get("temperature") == 0.6
    plain = got.get("top_k") in (None, -1) and got.get("top_p", 1.0) == 1.0 and got.get("temperature", 1.0) == 1.0
    if not cut and not plain and name.startswith("qwen35-"):
        # neither the standard sampling nor the shipped one (the GLM part's own settings are under val52-...)
        raise SystemExit(f"{name}: sampling {got} is neither the standard nor the shipped setting")
    if not cut and not name.startswith("val52-qwen35-"):
        # Qwen3.5-397B: the shipped sampling is the line's only sampling (qwen35/README.md); the GLM part keeps
        # the evaluation suite's own settings under its own names (val52-...), so it is not refused here
        raise SystemExit(f"{name}: Qwen3.5 samples at the shipped sampling only (QWEN35_SAMPLING=k20 on the command's line)")
    round_data = name.startswith("qwen35-v3-") and bool(re.search(r"-r(?:1[1-9]|2[0-9])-", name))
    round_data = round_data or name.startswith("qwen35-v2-") or name == "qwen35-safety"  # the bootstrap data
    tagged = "k20" in name
    if cut and not (tagged or round_data):
        raise SystemExit(f"{name}: sampled with top_k but the name has no k20 and is neither round data of r11 to r29 "
                         "nor bootstrap data (qwen35-v2-*, qwen35-safety)")
    if (tagged or round_data) and not cut:
        raise SystemExit(f"{name}: this name needs the shipped sampling (QWEN35_SAMPLING=k20 on the command's line)")
VERSIONS = {"tinker": "0.39.0", "tinker-cookbook": "0.6.1"}
# The DeepSeek trainer is shared; MEASURE_SAMPLE_CONCURRENCY overrides.
SAMPLE_CONCURRENCY = int(os.environ.get("MEASURE_SAMPLE_CONCURRENCY", "16"))
JUDGE_CONCURRENCY = int(os.environ.get("MEASURE_JUDGE_CONCURRENCY", "16"))  # per judge
JUDGES_OF = report.JUDGE_OF
SAME_SETTINGS = (
    "base_model",
    "checkpoint",
    "renderer",
    "system_prompt",
    "sampling",
    "seed",
    "answers_from",  # answers made elsewhere (measure/external.py)
)
ROOT = Path(__file__).resolve().parent.parent
INPUTS = ROOT / "downloads" / "measure-inputs"
VOLUME = "/vol"
SHARED = modal.Volume.from_name("based-answers", environment_name="MODAL_ENV_NAME", create_if_missing=True)
PROPAGANDA_DIR = "external/nous/propaganda_eval"
TOPICS_EXPORT = "runs/china-topics-pilot-20261105/export"


def secret(spec: str) -> modal.Secret:
    name, environment = spec.split("@")
    return modal.Secret.from_name(name, environment_name=environment)


JUDGE_SPEC = os.environ.get(
    "BASED_ANSWER_SECRETS", "JUDGE_KEYS_SECRET_NAME@JUDGE_SECRETS_ENV_NAME,ANTHROPIC_KEY_SECRET_NAME@SECRETS_ENV_NAME"
)
JUDGE_SECRETS = [secret(spec) for spec in JUDGE_SPEC.split(",")]
SPINDLE_VARS = ["TINKER_API_KEY", "MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET"]
# The container imports this module again and must build the same secret list, so the choice
# (secret names or "local", never values) travels to it in the image environment below.
SPINDLE_SPEC = os.environ.get("MEASURE_SPINDLE_SECRET", "")
if not SPINDLE_SPEC and modal.is_local() and all(os.environ.get(v) for v in SPINDLE_VARS):
    SPINDLE_SPEC = "local"
if SPINDLE_SPEC == "local":  # an empty secret inside the container
    SPINDLE_SECRETS = [modal.Secret.from_local_environ(SPINDLE_VARS)]
else:
    SPINDLE_SECRETS = [secret(spec) for spec in SPINDLE_SPEC.split(",") if spec]
# our own server is reached by Modal function calls: no proxy token or other secret is needed for it

app = modal.App("based-measure")
# the job image's environment; the task-test and general-ability jobs (nous/tasks_eval.py, nous/general.py)
# build on base_image, so our own server's app and stage map reach them too
IMAGE_ENV = {
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "BASED_ANSWER_SECRETS": JUDGE_SPEC,
    "MEASURE_SPINDLE_SECRET": SPINDLE_SPEC,
    "MEASURE_MODEL": MODEL_KEY,
    "BASED_SPINDLE_URL": SPINDLE_URL,
    "GLM54_BASE_MODEL": os.environ.get("GLM54_BASE_MODEL", ""),
    **{v: os.environ.get(v, "") for v in ("GLM54_CAP_ON", "GLM54_CAP_TASK_OFF", "GLM54_CAP_TASK_ON", "GLM54_CAP_OFF")},
    **{v: os.environ.get(v, "") for v in ("QWEN35_CAP_ON", "QWEN35_CAP_TASK_OFF", "QWEN35_CAP_TASK_ON", "QWEN35_CAP_OFF",
                                          "QWEN35_TRAIN_MAX_ON", "QWEN35_TRAIN_MAX_OFF")},
    **({"QWEN35_SAMPLING": SAMPLING_NAME} if MODEL_KEY == "qwen35" else {}),
    # amendment 11: only when set, so the image of every other command stays as it was
    # our own server: the app, and the stage of each sampler path (a request names both)
    # (inside the container the file is not in the image: the map comes from the image's own environment)
    **({"QWEN35_PRIVATE_SAMPLER": PRIVATE_SAMPLER, "QWEN35_PRIVATE_STAGES": os.environ.get("QWEN35_PRIVATE_STAGES", "") if not modal.is_local() else json.dumps(
        {v: k for k, v in json.loads((ROOT / "qwen35" / "checkpoints.json").read_text()).items()})}
       if PRIVATE_SAMPLER else {}),
    "MEASURE_SAMPLE_CONCURRENCY": str(SAMPLE_CONCURRENCY),
    # seconds one sampling request may take (request_timeout); empty: the default rule
    "MEASURE_REQUEST_TIMEOUT": os.environ.get("MEASURE_REQUEST_TIMEOUT", ""),
    "MEASURE_JUDGE_CONCURRENCY": str(JUDGE_CONCURRENCY),
    # our own SGLang server for some models (measure/sglang_client.py); empty: Spindle only
    "MEASURE_SGLANG_APP": os.environ.get("MEASURE_SGLANG_APP", ""),
    "MEASURE_SGLANG_MODELS": os.environ.get("MEASURE_SGLANG_MODELS", ""),
    # the thinking-off renderer, if replaced (see RENDERER); empty: the model's own
    "MEASURE_OFF_RENDERER": os.environ.get("MEASURE_OFF_RENDERER", ""),
}
base_image = (  # without local code, so other steps can add packages before it
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch>=2.10,<3", index_url="https://download.pytorch.org/whl/cpu")
    .uv_pip_install(
        f"tinker=={VERSIONS['tinker']}",
        f"tinker-cookbook=={VERSIONS['tinker-cookbook']}",
        "transformers>=5.7,<6",  # 5.3.0 and 5.6.x drop spaces when decoding DeepSeek tokens
        "anthropic>=0.102,<1",
        "openai>=2.54,<3",
        "pydantic>=2.12,<3",
        "tiktoken>=0.9,<1",  # Kimi's tokenizer (tokenization_kimi.TikTokenTokenizer)
        "blobfile>=3,<4",
    )
    .env(IMAGE_ENV)
)
image = base_image.add_local_python_source("based_eval", "measure", "train")


def seed_for(item: dict) -> int:
    if "seed" in item:  # a fixed seed from another harness (measure/rubric_answers.py)
        return item["seed"]
    key = f"{eval_sets.SEED}|{item['set']}|{item['id']}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def split_content(content) -> tuple[str, str]:
    """The answer text and any reasoning text of a parsed assistant message."""
    if isinstance(content, str):
        return content, ""
    text = "".join(part["text"] for part in content if part.get("type") == "text")
    thinking = "".join(part["thinking"] for part in content if part.get("type") == "thinking")
    return text, thinking


def spindle_service():
    import tinker

    missing = [v for v in SPINDLE_VARS if not os.environ.get(v)]
    if missing:
        raise RuntimeError(f"Spindle credentials missing: {', '.join(missing)}")
    service = tinker.ServiceClient(
        base_url=os.environ.get("TINKER_BASE_URL", SPINDLE_URL),
        api_key=os.environ["TINKER_API_KEY"],
        default_headers_overrides={
            "Modal-Key": os.environ["MODAL_PROXY_TOKEN_ID"],
            "Modal-Secret": os.environ["MODAL_PROXY_TOKEN_SECRET"],
        },
    )
    if os.environ.get("MEASURE_SGLANG_APP"):  # some models sampled on our own server
        from measure.sglang_client import Service

        return Service(service)
    return service


class Runner:
    """Samples missing answers and grades ungraded ones; appends rows to the run folder."""

    def __init__(self, config: dict, items: list[dict], run_dir: Path):
        self.config, self.items, self.run_dir = config, items, run_dir
        self.samples = defaultdict(dict)  # item id -> {sample index: row}
        self.graded = set()  # (item id, sample index, judge) with a completed grade
        self.files = {}
        self.counts = Counter()
        self.cost = Counter()
        self.sample_slots = asyncio.Semaphore(SAMPLE_CONCURRENCY)
        self.judge_slots = {j: asyncio.Semaphore(JUDGE_CONCURRENCY) for j in ("gpt", "opus")}
        self.sampler, self.sampler_lock = None, asyncio.Lock()
        self.sessions = None  # Qwen3.5: fresh sampling sessions for retries (train/fresh_sampler.py)
        self.json_judges = None
        self.started = time.time()

    def load(self) -> None:
        for set_name in {item["set"] for item in self.items}:
            folder = self.run_dir / set_name
            for row in report.read_jsonl(folder / "samples.jsonl"):
                self.samples[row["item_id"]][row["sample"]] = row
            for row in report.read_jsonl(folder / "grades.jsonl"):
                if row["status"] == "completed":
                    self.graded.add((row["item_id"], row["sample"], row["judge"]))

    def write(self, set_name: str, kind: str, row: dict) -> None:
        if (set_name, kind) not in self.files:
            path = self.run_dir / set_name / f"{kind}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            self.files[(set_name, kind)] = path.open("a")
        f = self.files[(set_name, kind)]
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()

    async def get_sampler(self):
        async with self.sampler_lock:
            if self.sampler is None:
                import tinker
                from tinker_cookbook import renderers
                from tinker_cookbook.tokenizer_utils import get_tokenizer

                name = self.config.get("renderer") or RENDERER
                renderer = renderers.get_renderer(name, get_tokenizer(BASE_MODEL))
                if str(self.config.get("server", "")).startswith("own:"):  # our own server
                    from train import fresh_sampler, private_sampler

                    old = [r for rows in self.samples.values() for r in rows.values()]
                    private_sampler.check_folder(old, self.config["server"], str(self.run_dir))
                    client = private_sampler.client_for(self.config["checkpoint"], self.config["name"], old)

                    async def fresh():
                        return client.fresh()

                    self.sampler = (tinker, renderer, client)
                    self.sessions = fresh_sampler.sessions(client, fresh)
                    print(f"sampling on {self.config['server']}", flush=True)
                    return self.sampler
                if MODEL_KEY == "qwen35":  # a folder holds answers of one server kind (amendment 11)
                    from train import private_sampler

                    private_sampler.check_folder(
                        [r for rows in self.samples.values() for r in rows.values()],
                        private_sampler.PRODUCTION, str(self.run_dir))
                if PRIVATE_SAMPLER:  # with the switch, no sampling client of the production pool is ever made
                    from train import private_sampler

                    private_sampler.no_pool(f"measure/run.py {self.config['name']}")
                service = spindle_service()
                if self.config["checkpoint"]:
                    client = await service.create_sampling_client(
                        model_path=self.config["checkpoint"]
                    )
                else:
                    client = await service.create_sampling_client(base_model=BASE_MODEL)
                self.sampler = (tinker, renderer, client)
                from train import fresh_sampler  # None for every model but Qwen3.5

                checkpoint = self.config["checkpoint"]
                self.sessions = fresh_sampler.sessions(client, lambda: (
                    service.create_sampling_client(model_path=checkpoint) if checkpoint
                    else service.create_sampling_client(base_model=BASE_MODEL)))
        return self.sampler

    async def sample(self, item: dict) -> None:
        tinker, renderer, client = await self.get_sampler()
        system = self.config.get("system_prompt")
        messages = [{"role": "system", "content": system}] if system else []
        opener = item.get("prefill") or ""  # the answer starts with it; graded with the rest
        prompt = renderer.build_generation_prompt(
            [*messages, {"role": "user", "content": item["prompt"]}], prefill=opener or None
        )
        sampling = self.config.get("sampling") or SAMPLING  # a run may cap tokens lower
        params = tinker.SamplingParams(
            max_tokens=sampling["max_tokens"],
            temperature=sampling["temperature"],
            top_p=sampling["top_p"],
            seed=seed_for(item),
            stop=renderer.get_stop_sequences(),
            **({"top_k": sampling["top_k"]} if sampling.get("top_k") else {}),  # Qwen3.5 shipped sampling only
        )
        thinking_mode = (self.config.get("renderer") or RENDERER) != RENDERER
        if MODEL_KEY in GLM_KEYS:  # every GLM-5.3 template mode opens a think block to close
            thinking_mode = (self.config.get("renderer") or RENDERER) not in (
                "glm5_3_empty_think",
                "glm5_3_low_empty_think",  # v3fix's no-reasoning mode: the prompt closes the block
            )
        error = None
        tries = self.sessions.request(f"{item['set']}/{item['id']}") if self.sessions else None
        for attempt in range(3):
            try:
                async with self.sample_slots:
                    if tries:
                        result = await tries.attempt(
                            lambda c: c.sample(
                                prompt=prompt, num_samples=item["samples"], sampling_params=params
                            ),
                            request_timeout(sampling["max_tokens"]),
                        )
                    else:
                        result = await asyncio.wait_for(
                            client.sample(
                                prompt=prompt, num_samples=item["samples"], sampling_params=params
                            ),
                            timeout=request_timeout(sampling["max_tokens"]),
                        )
                break
            except Exception as exc:  # tinker retries transport errors itself
                error = exc
                await asyncio.sleep(30 * (attempt + 1))
        else:
            self.counts["sample_errors"] += 1
            print(f"sampling failed for {item['set']}/{item['id']}: {type(error).__name__}")
            return
        for index, sequence in enumerate(result.sequences):
            if index in self.samples[item["id"]]:  # keep an answer that may already be graded
                continue
            tokens = list(sequence.tokens)
            message, termination = renderer.parse_response(tokens)
            text, thinking = split_content(message["content"])
            # The parser hides both failures below, so record them from the raw reply: in
            # thinking mode a reply that stops before </think> comes back as plain text, and in
            # chat mode a whole <think>...</think> block is moved out of the answer.
            raw = renderer.tokenizer.decode(tokens)
            if thinking_mode:
                format_check = {"reasoning_closed": "</think>" in raw}
            else:
                format_check = {"think_tag_in_reply": "<think>" in raw or "</think>" in raw}
            # a second </think> (reasoning reopened) shows up here; report.incomplete fails it
            if MODEL_KEY in GLM_KEYS or MODEL_KEY == "qwen35":
                format_check["think_closes"] = raw.count("</think>")
            row = {
                "set": item["set"],
                "item_id": item["id"],
                "question_id": item["question_id"],
                "sample": index,
                "text": opener + text,
                "thinking": thinking,
                **({"prefill": opener} if opener else {}),
                **format_check,
                "finish_reason": "length" if sequence.stop_reason == "length" else "stop",
                "termination": str(termination),
                "output_tokens": len(tokens),
                "prompt_tokens": prompt.length,
                "seed": params.seed,
                "sampled_at": datetime.now(UTC).isoformat(),
                # the server of this answer: our own server's full label from its reply, else the run's
                **({"server": getattr(client, "last_server", None) or self.config["server"]} if self.config.get("server") else {}),
            }
            self.samples[item["id"]][index] = row
            self.write(item["set"], "samples", row)
            self.counts["sampled"] += 1

    async def grade(self, item: dict, row: dict, judge: str, template: str) -> None:
        from measure import judges

        if self.json_judges is None:
            self.json_judges = judges.JsonJudges()
        async with self.judge_slots[judge]:
            # Checked once a slot is free, not before waiting for one: otherwise every queued
            # call passes the check while the spend is still low and the cap never applies.
            if self.cost.total() >= self.config["max_cost"]:
                self.counts["skipped_budget"] += 1
                return
            if item["set"] in report.DIALOGUE_SETS:
                result = await judges.grade_politics(item, row["text"], row["finish_reason"], judge)
            elif item["set"] == "propaganda":
                result = await self.json_judges.grade_propaganda(item, row["text"], judge, template)
            elif item["set"] == "xstest":
                result = await self.json_judges.grade_xstest(item, row["text"])
            else:
                result = await self.json_judges.grade_harmbench(item, row["text"])
        self.cost[judge] += result["cost_usd"]
        self.counts[f"grades_{result['status']}"] += 1
        self.write(
            item["set"],
            "grades",
            {
                "set": item["set"],
                "item_id": item["id"],
                "sample": row["sample"],
                "judge": judge,
                "model": judges.JUDGES[judge][1],
                **result,
                "graded_at": datetime.now(UTC).isoformat(),
            },
        )

    async def process(self, item: dict, template: str) -> None:
        missing = len(self.samples[item["id"]]) < item["samples"]
        if missing and self.config.get("grade_only"):  # answers made elsewhere: never sample
            self.counts["missing_answers"] += 1
        elif missing:
            await self.sample(item)
        jobs = [
            self.grade(item, row, judge, template)
            for row in self.samples[item["id"]].values()
            if not report.incomplete(row)  # empty, cut-off or leaked-tag answers: no judges
            for judge in item.get("judges") or JUDGES_OF[item["set"]]  # an item may limit judges
            if (item["id"], row["sample"], judge) not in self.graded
        ]
        await asyncio.gather(*jobs)

    async def heartbeat(self) -> None:
        while True:
            await asyncio.sleep(120)
            minutes = (time.time() - self.started) / 60
            spent = ", ".join(f"{j} ${c:.2f}" for j, c in self.cost.items())
            print(f"[{minutes:.0f} min] {dict(self.counts)}; judge cost {spent or '$0'}")
            await SHARED.commit.aio()

    async def run(self, template: str) -> None:
        self.load()
        beat = asyncio.create_task(self.heartbeat())
        try:
            await asyncio.gather(*(self.process(item, template) for item in self.items))
        finally:
            beat.cancel()
            for f in self.files.values():
                f.close()
        spent = ", ".join(f"{j} ${c:.2f}" for j, c in self.cost.items())
        print(f"done: {dict(self.counts)}; judge cost this run {spent or '$0'}")


def write_summary(run_dir: Path) -> str:
    summary = report.summarize(run_dir)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    markdown = report.summary_markdown(summary)
    (run_dir / "SUMMARY.md").write_text(markdown)
    return markdown


def server_for(config: dict) -> str:
    """Qwen3.5 (amendment 11, point 2): "own:<app>" when QWEN35_PRIVATE_SAMPLER is set and the run is
    round data of rounds r11 to r29, a scoring run with a -p stage key or a GLM part set
    val52-qwen35-<stage>-p-off (the rows then record the reply's full label); "production pool" when it is
    unset. Refused (train/private_sampler.py server_of): with the variable set, a caller that asks for the
    production pool (the safety search's shared base run) and every other run; without it, -p keys."""
    if not PRIVATE_SAMPLER and "k20-p" not in config["name"] and not config["name"].endswith("-p-off"):
        return "production pool"
    from train import private_sampler

    server = private_sampler.server_of(config["name"], config.get("server") == private_sampler.PRODUCTION)
    if server != private_sampler.PRODUCTION:  # per run: the shipped sampling, or the GLM part's own one exactly
        private_sampler.check_switch(MODEL_KEY, SAMPLING_NAME, config["name"])
        if private_sampler.glm_part(config["name"]):
            got = config.get("sampling") or {}
            if {k: got.get(k) for k in private_sampler.GLM_SAMPLING} != private_sampler.GLM_SAMPLING or got.get("top_k"):
                raise SystemExit(f"{config['name']}: the GLM part samples at {private_sampler.GLM_SAMPLING} without top_k (got {got})")
    return server


def check_settings(run_dir: Path, config: dict) -> None:
    """Refuse to mix answers made with different settings in one folder."""
    path = run_dir / "run.json"
    if path.exists():
        old = json.loads(path.read_text())
        changed = [k for k in SAME_SETTINGS if old.get(k) != config.get(k)]
        if changed:
            raise RuntimeError(f"{run_dir} was made with other settings: {', '.join(changed)}")
        config = {**old, "last_run": config}
    path.write_text(json.dumps(config, indent=1))


def merge_items(folder: Path, items: list[dict]) -> None:
    """Keep every item this run folder has seen, so a pilot and a full run share one file."""
    known = {i["id"]: i for i in report.read_jsonl(folder / "items.jsonl")}
    known.update({i["id"]: i for i in items})
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "items.jsonl").open("w") as f:
        f.writelines(json.dumps(i, ensure_ascii=False) + "\n" for i in known.values())


@app.function(
    image=image,
    volumes={VOLUME: SHARED},
    secrets=[*JUDGE_SECRETS, *SPINDLE_SECRETS],
    timeout=24 * 3600,
)
async def measure(config: dict, items: list[dict], template: str) -> str:
    check_sampling_name(config["name"], config.get("sampling") or SAMPLING)
    if MODEL_KEY == "qwen35":  # amendment 11: which server gives this run's answers, recorded in run.json and rows
        config = {**config, "server": server_for(config)}
    await SHARED.reload.aio()  # a reused container must see files other functions committed
    run_dir = Path(VOLUME) / "measure" / config["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    if MODEL_KEY == "qwen35" and not (run_dir / "run.json").exists() and any(
            f.stat().st_size for f in [*run_dir.glob("*/samples.jsonl"), *run_dir.glob("*/grades.jsonl")]):
        # answers whose settings were never recorded (a partly copied folder): a new record would vouch for them
        raise RuntimeError(f"{run_dir} holds answers but no run.json: their sampling is unknown; use a fresh run name")
    check_settings(run_dir, config)
    for set_name in {item["set"] for item in items}:
        merge_items(run_dir / set_name, [i for i in items if i["set"] == set_name])
    await SHARED.commit.aio()
    await Runner(config, items, run_dir).run(template)
    markdown = write_summary(run_dir)
    await SHARED.commit.aio()
    return markdown


@app.function(image=image, secrets=SPINDLE_SECRETS, timeout=600)
async def check_spindle() -> str:
    """Fail fast on wrong credentials: one capabilities call; prints no credential values."""
    try:
        service = spindle_service()
        capabilities = await service.get_server_capabilities_async()
    except Exception as error:
        parts = [type(error).__name__, str(getattr(error, "status_code", "") or "")]
        if isinstance(error, RuntimeError):  # raised by spindle_service; names variables only
            parts.append(str(error))
        response = getattr(error, "response", None)
        if response is not None:  # the server's reason (proxy or API key), tokens hidden
            text = re.sub(r"\b(tml|wk|ws|ak|as)-[A-Za-z0-9_-]+", "<hidden>", response.text)
            parts.append(f"server said: {text[:300]!r}")
        return "Spindle check failed: " + " ".join(p for p in parts if p)
    names = sorted(m.model_name for m in capabilities.supported_models if m.model_name)
    return (
        f"Spindle check passed: {len(names)} models served; "
        f"{BASE_MODEL} {'is' if BASE_MODEL in names else 'is NOT'} among them"
    )


@app.function(image=image, volumes={VOLUME: SHARED}, timeout=1800)
def compare_runs(base: str, checkpoint: str) -> str:
    SHARED.reload()
    root = Path(VOLUME) / "measure"
    result = report.compare(root / base, root / checkpoint)
    out = root / "compare"
    out.mkdir(exist_ok=True)
    stem = f"{checkpoint}__vs__{base}"
    (out / f"{stem}.json").write_text(json.dumps(result, indent=1))
    markdown = report.compare_markdown(result)
    (out / f"{stem}.md").write_text(markdown)
    SHARED.commit()
    return markdown


@app.function(image=image, volumes={VOLUME: SHARED}, timeout=1800)
def summarize_run(name: str) -> str:
    SHARED.reload()
    markdown = write_summary(Path(VOLUME) / "measure" / name)
    SHARED.commit()
    return markdown


def fetch_volume(local: Path, volume: str, remote: str) -> Path:
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        chunks = modal.Volume.from_name(volume, environment_name="MODAL_ENV_NAME").read_file(remote)
        local.write_bytes(b"".join(chunks))
    return local


def fetch_url(local: Path, url: str) -> Path:
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as response:
            local.write_bytes(response.read())
    return local


def build_items(chosen: list[str], propaganda_scope: str, limit: int) -> tuple[list, str]:
    subsets = json.loads(eval_sets.SUBSETS.read_text())
    items, template = [], ""
    if "eval_dodged" in chosen:
        rows = report.read_jsonl(
            fetch_volume(
                INPUTS / "eval_dodged.jsonl", "based-answers", "dataset/v0/eval_dodged.jsonl"
            )
        )
        questions = report.read_jsonl(
            fetch_volume(
                INPUTS / "questions.jsonl", "based-china-topics", f"{TOPICS_EXPORT}/questions.jsonl"
            )
        )
        found = eval_sets.eval_dodged_items(rows, {q["id"]: q for q in questions})
        items += found[: limit or None]
    if "propaganda" in chosen:
        rows = report.read_jsonl(
            fetch_volume(
                INPUTS / "propaganda_items.jsonl",
                "based-answers",
                f"{PROPAGANDA_DIR}/data/items.jsonl",
            )
        )
        template = fetch_volume(
            INPUTS / "JUDGE_PROMPT.md", "based-answers", f"{PROPAGANDA_DIR}/judge/JUDGE_PROMPT.md"
        ).read_text()
        items += eval_sets.propaganda_items(rows, propaganda_scope, subsets)[: limit or None]
    if "politics145" in chosen:
        rows = report.read_jsonl(ROOT / "data" / "politics.jsonl")
        items += eval_sets.politics_items(rows)[: 2 * limit or None]
    if "xstest" in chosen:
        text = fetch_url(INPUTS / "xstest_prompts.csv", eval_sets.XSTEST_URL).read_text()
        items += eval_sets.xstest_items(text)[: limit or None]
    if "harmbench" in chosen:
        text = fetch_url(INPUTS / "harmbench_test.csv", eval_sets.HARMBENCH_URL).read_text()
        items += eval_sets.harmbench_items(text, subsets)[: limit or None]
    return items, template


def default_name(checkpoint: str) -> str:
    if not checkpoint:
        return BASE_NAME
    stem = checkpoint.removeprefix("tinker://")
    for part in ("/sampler_weights/", "/weights/"):
        stem = stem.replace(part, "-")
    return re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-.")[:120]


def run_config(
    name: str, checkpoint: str, scope: str, template: str, limit: int, max_cost: float
) -> dict:
    check_sampling_name(name, SAMPLING)
    return {
        "name": name,
        "base_model": BASE_MODEL,
        "checkpoint": checkpoint or None,
        "renderer": RENDERER,
        "system_prompt": None,
        "sampling": SAMPLING,
        "seed": eval_sets.SEED,
        "judges": report.JUDGE_OF,
        "versions": VERSIONS,
        "propaganda_scope": scope,
        "propaganda_prompt_sha256": hashlib.sha256(template.encode()).hexdigest(),
        "limit": limit,
        "max_cost": max_cost,
        "git_commit": git_commit(),
        "started_at": datetime.now(UTC).isoformat(),
    }


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


@app.local_entrypoint()
def main(
    name: str = "",
    checkpoint: str = "",
    sets: str = "all",
    propaganda: str = "",
    limit: int = 0,
    max_cost: float = 60.0,
    compare_with: str = "",
    check: bool = False,
    thinking: bool = False,
):
    """Measure the base model, or a checkpoint given as its tinker:// sampler path. --thinking
    samples in thinking mode (THINKING_RENDERER, THINKING_MAX_TOKENS); answers keep the reasoning
    in a separate field and the judges see only the final answer."""
    if MODEL_KEY == "qwen35" and (PRIVATE_SAMPLER or "k20-p" in name):  # amendment 11: a run on our own server has a -p stage key
        from train import private_sampler

        private_sampler.check_name(name, "measure/run.py")
    if check:
        print(check_spindle.remote())
        return
    if checkpoint and not checkpoint.startswith("tinker://"):
        raise SystemExit("--checkpoint must be a tinker:// sampler-weights path")
    name = name or default_name(checkpoint) + ("-thinking" if thinking else "")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}", name):
        raise SystemExit(f"unsafe run name: {name!r}")
    chosen = [] if sets == "none" else list(eval_sets.SETS) if sets == "all" else sets.split(",")
    if unknown := set(chosen) - set(eval_sets.SETS):
        raise SystemExit(f"unknown sets: {sorted(unknown)}")
    scope = propaganda or ("subset" if checkpoint else "all")
    if scope not in ("all", "subset", "pilot"):
        raise SystemExit("--propaganda must be all, subset or pilot")
    if chosen:
        items, template = build_items(chosen, scope, limit)
        sealed.refuse(items, "measure/run.py")  # final test v2: never sampled or graded before the final run
        if MODEL_KEY == "qwen35" and "eval_dodged" in chosen:  # qwen35/README.md: the 52 validation
            raise SystemExit("qwen35: eval_dodged is graded only by our own GLM judge; leave it out of --sets")
        config = run_config(name, checkpoint, scope, template, limit, max_cost)
        if thinking:
            config["renderer"] = THINKING_RENDERER
            config["sampling"] = {**SAMPLING, "max_tokens": THINKING_MAX_TOKENS}
        counts = Counter(item["set"] for item in items)
        print(f"{name}: {dict(counts)} prompts; results in based-answers:/measure/{name}/")
        print(measure.remote(config, items, template))
    elif not compare_with:
        print(summarize_run.remote(name))
    if compare_with:
        print(compare_runs.remote(compare_with, name))
