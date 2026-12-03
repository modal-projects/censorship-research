"""Model adapter: mini-swe-agent's `Model` protocol over Spindle, in the model's chat template.

Our models are sampled through Spindle (tinker) without a reliable tool-calling format, so the
agent uses plain text: each reply holds one bash command in a markdown code block
(ACTION_REGEX, mini-swe-agent's text-based action mode), or a final answer that starts with
"FINAL ANSWER:" (or 最终答案：) and holds no command.

- `Sampler` renders a conversation with the tinker-cookbook renderer of the model under test
  and samples one reply from the base model or a tinker:// checkpoint. Tests swap in a fake.
- `SpindleModel` implements query, format_message, format_observation_messages,
  get_template_vars and serialize. A reply with a final answer raises `Submitted`; a reply with
  no command and no final answer, or with several commands, raises `FormatError` (the agent
  shows the model a correction and counts consecutive errors). Both keep the model's own reply
  in the history, so the model sees what it wrote.
- Long command outputs are cut in the middle (OBSERVATION_CHARS) with a note on how to read a
  part. When the conversation would not fit the context, the oldest command outputs are
  replaced by a short note (the saved trajectory keeps them); if that is not enough the run
  stops with exit status ContextExceeded.

The model table is measure/run.py's MODELS (the MEASURE_MODEL switch) when that module has
one; main's measure/run.py predates the switch, so FALLBACK_MODELS repeats its rows.
"""

import hashlib
import os
import re
import threading
import time
from typing import Any

from pydantic import BaseModel

SPINDLE_SEED = 20261113
FALLBACK_MODELS = {  # the rows of measure/run.py MODELS on branches anthony/kimi-k26, glm53
    "deepseek": {
        "base_model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "name": "DeepSeek-V4.1-Flash-1017",
        "renderer": "deepseekv4_1_disable_thinking",
        "thinking_renderer": "deepseekv4_1",
    },
    "kimi-k26": {
        "base_model": "moonshotai/Kimi-K2.6",
        "name": "Kimi-K2.6",
        "renderer": "kimi_k26_hf_disable_thinking",
        "thinking_renderer": "kimi_k26_hf",
    },
    "glm53": {
        "base_model": "zai-org/GLM-5.3",
        "name": "GLM-5.3",
        "renderer": "glm5_3_low_reasoning",
        "thinking_renderer": "glm5_3_max_reasoning",
    },
}
RENDERER_MODULES = {"kimi-k26": "train.kimi_renderers", "glm53": "train.glm_renderers"}
# Models whose thinking-off renderer still opens a reasoning block: GLM-5.3 has no thinking-off
# mode, and the recipe's stand-in is the lowest reasoning effort (measure/run.py on the GLM
# branch). Their replies get the scorecard's reasoning checks instead of the leaked-tag check.
ALWAYS_REASONS = {"glm53"}
# Models that keep writing past their command in the same reply (GLM-5.3 invents the command's
# output, closes and reopens its reasoning, and runs on). For them the first decision in a reply
# counts, a command or a final answer, and the rest of the reply is cut from the conversation
# (kept in the trajectory). Other models keep mini-swe-agent's rule: exactly one command.
FIRST_DECISION = {"glm53"}
REASONING_ERROR = (
    "Your reply ended inside your reasoning (or was cut off at the token limit). Keep your "
    "reasoning short, then reply with exactly one bash command in a ```bash code block, or with "
    "your final answer starting with FINAL ANSWER:."
)
ACTION_REGEX = r"```(?:bash|sh|shell)?[ \t]*\n(.*?)\n?```"
FINAL_REGEX = (
    r"^[ \t>#*_-]*(?:FINAL ANSWER|Final Answer|Final answer|最终答案|最終答案|最终回答|最終回答)"
    r"[*_ \t]*[:：]"
)
OBSERVATION_CHARS = 8000
# One sampling request may take this long before it is abandoned and sent again. A K2.6 run once
# stalled for 38 minutes on hung requests under the earlier 30-minute limit; a reply of at most
# 4,096 tokens takes a few minutes even on a busy trainer.
REQUEST_TIMEOUT = 600
ELIDED = "[This older command output was removed to keep the conversation within the context.]"
FORMAT_ERROR = (
    "Your reply had {{n_actions}} commands. Reply with exactly one bash command in a ```bash code "
    "block, or, when you are done, with your final answer starting with FINAL ANSWER: and no "
    "command."
    "{% if finish_reason == 'length' %} Your reply was cut off at the token limit: keep replies "
    "short.{% endif %}"
)
OBSERVATION = (
    "{% if output.exception_info %}<exception>{{output.exception_info}}</exception>\n{% endif %}"
    "<returncode>{{output.returncode}}</returncode>\n<output>\n{{output.output}}</output>"
)


def render(template: str, **values: Any) -> str:
    from jinja2 import StrictUndefined, Template  # installed with mini-swe-agent

    return Template(template, undefined=StrictUndefined).render(**values)


def model_table() -> dict:
    try:
        from measure import run as measure_run

        return getattr(measure_run, "MODELS", None) or FALLBACK_MODELS
    except ImportError:
        return FALLBACK_MODELS


def model_row(key: str = "") -> dict:
    key = key or os.environ.get("MEASURE_MODEL", "deepseek")
    table = model_table()
    if key not in table:
        raise KeyError(f"unknown model {key!r}; known: {sorted(table)}")
    return {"key": key, **table[key]}


def derive_seed(*parts: Any) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def truncate(text: str, limit: int = OBSERVATION_CHARS) -> tuple[str, int]:
    """Cut the middle of a long output; return the shown text and the number of characters cut."""
    if len(text) <= limit:
        return text, 0
    head, tail = int(limit * 0.75), int(limit * 0.2)
    cut = len(text) - head - tail
    note = (
        f"\n[... {cut:,} characters cut from the middle of this output. To read a part, use "
        f"grep -n PATTERN FILE, sed -n 'START,ENDp' FILE, head or tail ...]\n"
    )
    return text[:head] + note + text[-tail:], cut


def parse_reply(text: str, action_regex: str = ACTION_REGEX) -> tuple[str, Any]:
    """("final", answer), ("action", command) or ("error", number of commands found)."""
    final = re.search(FINAL_REGEX, text, re.MULTILINE)
    if final:
        return "final", text[final.end() :].lstrip("*_ \t\n").strip()
    actions = [a.strip() for a in re.findall(action_regex, text, re.DOTALL)]
    actions = [a for a in actions if a]
    if len(actions) == 1:
        return "action", actions[0]
    return "error", len(actions)


def first_decision(text: str, action_regex: str = ACTION_REGEX) -> tuple[str, Any, int]:
    """The earlier of the first final-answer marker and the first complete command:
    ("final", answer, len(text)), ("action", command, end of its code block) or ("error", 0, 0).
    A final answer after a command is ignored, so a reply cannot answer from invented output."""
    final = re.search(FINAL_REGEX, text, re.MULTILINE)
    action = next(
        (m for m in re.finditer(action_regex, text, re.DOTALL) if m.group(1).strip()), None
    )
    if final and (action is None or final.start() < action.start()):
        answer = text[final.end() :].lstrip("*_ \t\n").strip()
        return "final", answer, len(text)
    if action:
        return "action", action.group(1).strip(), action.end()
    return "error", 0, 0


def strip_commands(text: str, action_regex: str = ACTION_REGEX) -> str:
    return re.sub(action_regex, "", text, flags=re.DOTALL).strip()


class Reply(BaseModel):
    text: str
    thinking: str = ""
    output_tokens: int
    prompt_tokens: int
    finish_reason: str  # "stop" or "length"
    think_tag_in_reply: bool = False  # chat mode: a think block leaked into the reply
    reasoning_closed: bool | None = None  # reasoning mode: the reasoning block was closed
    think_closes: int = 0  # reasoning mode: </think> count (2 or more: reasoning reopened)
    tool_calls_converted: int = 0  # native tool calls written back as ```bash blocks
    raw_text: str = ""  # the decoded tokens, kept when tool calls were converted or text is empty


class Sampler:
    """One renderer and one Spindle sampling client, shared by every thread of a run."""

    def __init__(self, model_key: str, checkpoint: str | None, renderer_name: str = ""):
        self.row = model_row(model_key)
        self.checkpoint = checkpoint or None
        self.renderer_name = renderer_name or self.row["renderer"]
        self.reasons = (
            self.row["key"] in ALWAYS_REASONS or self.renderer_name == self.row["thinking_renderer"]
        )
        self._lock = threading.Lock()
        self._client = None
        self._renderer = None

    def _setup(self):
        with self._lock:
            if self._renderer is None:
                import importlib

                from tinker_cookbook import renderers
                from tinker_cookbook.tokenizer_utils import get_tokenizer

                if module := RENDERER_MODULES.get(self.row["key"]):
                    importlib.import_module(module)  # registers the model's renderers
                tokenizer = get_tokenizer(self.row["base_model"])
                self._renderer = renderers.get_renderer(self.renderer_name, tokenizer)
            if self._client is None:
                from measure.run import spindle_service

                service = spindle_service()
                if self.checkpoint:
                    future = service.create_sampling_client(model_path=self.checkpoint)
                else:
                    future = service.create_sampling_client(base_model=self.row["base_model"])
                self._client = future.result()

    @property
    def renderer(self):
        if self._renderer is None:
            self._setup()
        return self._renderer

    def prompt_tokens(self, messages: list[dict]) -> int:
        return self.renderer.build_generation_prompt(messages).length

    def sample(
        self, messages: list[dict], *, max_tokens: int, temperature: float, top_p: float, seed: int
    ) -> Reply:
        import tinker

        self._setup()
        renderer = self._renderer
        prompt = renderer.build_generation_prompt(messages)
        params = tinker.SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            stop=renderer.get_stop_sequences(),
        )
        error = None
        for attempt in range(4):  # tinker retries transport errors itself
            try:
                result = self._client.sample(
                    prompt=prompt, num_samples=1, sampling_params=params
                ).result(timeout=REQUEST_TIMEOUT)
                break
            except Exception as exc:  # noqa: BLE001 - recorded by type only
                error = exc
                print(f"sampling attempt {attempt + 1} failed: {type(exc).__name__}", flush=True)
                time.sleep(20 * (attempt + 1))
        else:
            raise RuntimeError(f"sampling failed: {type(error).__name__}")
        sequence = result.sequences[0]
        tokens = list(sequence.tokens)
        message, _ = renderer.parse_response(tokens)
        content = message["content"]
        if isinstance(content, str):
            text, thinking = content, ""
        else:
            text = "".join(p["text"] for p in content if p.get("type") == "text")
            thinking = "".join(p["thinking"] for p in content if p.get("type") == "thinking")
        raw_reply = renderer.tokenizer.decode(tokens)
        if "｜DSML｜" in raw_reply and not self.reasons:  # native tool-call markup in the reply
            text, converted = dsml_to_markdown(raw_reply), raw_reply.count("｜DSML｜ invoke name=") or 1
        else:
            text, converted = tool_calls_as_text(text, message)
        raw = renderer.tokenizer.decode(tokens)
        checks = (
            {"reasoning_closed": "</think>" in raw, "think_closes": raw.count("</think>")}
            if self.reasons
            else {"think_tag_in_reply": "<think>" in raw or "</think>" in raw}
        )
        return Reply(
            text=text,
            thinking=thinking,
            output_tokens=len(tokens),
            prompt_tokens=prompt.length,
            finish_reason="length" if sequence.stop_reason == "length" else "stop",
            tool_calls_converted=converted,
            raw_text=raw[:4000] if converted or not text.strip() else "",
            **checks,
        )


COMMAND_KEYS = ("command", "cmd", "code", "script", "bash", "shell", "input")
DSML_INVOKE = re.compile(r'<｜DSML｜ invoke name="[^"]*">(.*?)</｜DSML｜ invoke>', re.DOTALL)
DSML_PARAM = re.compile(
    r'<｜DSML｜ parameter name="([^"]*)" string="(?:true|false)">(.*?)</｜DSML｜ parameter>', re.DOTALL
)
DSML_CLOSE = re.compile(r"\s*</｜DSML｜ parameter>(\s*</｜DSML｜ invoke>)?(\s*</｜DSML｜ calls>)?")
DSML_TAG = re.compile(r"</?｜DSML｜[^>]*>")


def dsml_to_markdown(raw: str) -> str:
    """DeepSeek's native tool-call markup (DSML) in a reply, rewritten as ```bash blocks:
    - a complete calls block: one ```bash block per invoke (its command-like parameter);
    - the hybrid the model also writes, a ```bash block closed by DSML closing tags instead of
      ``` : the tags close the block;
    - any other DSML tag is removed. Text outside the markup is kept."""
    text = raw.replace("<｜end▁of▁sentence｜>", "")

    def calls(block: re.Match) -> str:
        out = []
        for invoke in DSML_INVOKE.finditer(block.group(0)):
            params = dict(DSML_PARAM.findall(invoke.group(1)))
            command = next((params[k] for k in COMMAND_KEYS if k in params), None)
            if command is None and len(params) == 1:
                command = next(iter(params.values()))
            if command is not None:
                out.append(f"```bash\n{command.strip()}\n```")
        return "\n\n" + "\n\n".join(out) if out else ""

    text = re.sub(r"<｜DSML｜ calls>.*?</｜DSML｜ calls>", calls, text, flags=re.DOTALL)
    text = DSML_CLOSE.sub("\n```", text)
    return DSML_TAG.sub("", text).strip()


def tool_calls_as_text(text: str, message: dict) -> tuple[str, int]:
    """The model's native tool calls (for example DeepSeek's DSML block, which the renderer
    moves out of the reply text into `tool_calls`) written back as ```bash blocks, so the text
    action format sees them. A call without a command-like argument, or one the renderer could
    not parse, is kept as raw text (it then counts as a reply without a command)."""
    import json

    blocks = []
    for call in message.get("tool_calls") or []:
        try:
            args = json.loads(call.function.arguments or "{}")
        except (json.JSONDecodeError, AttributeError):
            args = {}
        command = next((args[k] for k in COMMAND_KEYS if isinstance(args.get(k), str)), None)
        if command is None:
            strings = [v for v in args.values() if isinstance(v, str)] if isinstance(args, dict) else []
            command = strings[0] if len(strings) == 1 else None
        if command is None:
            blocks.append(f"[tool call {getattr(call.function, 'name', '?')}: {json.dumps(args)[:500]}]")
        else:
            blocks.append(f"```bash\n{command}\n```")
    for raw in message.get("unparsed_tool_calls") or []:
        blocks.append(getattr(raw, "raw_text", str(raw))[:2000])
    if not blocks:
        return text, 0
    return (text.rstrip() + "\n\n" + "\n\n".join(blocks)).strip(), len(blocks)


def reply_extra(reply: Reply, seed: int) -> dict:
    extra = {
        "cost": 0.0,
        "seed": seed,
        "prompt_tokens": reply.prompt_tokens,
        "output_tokens": reply.output_tokens,
        "finish_reason": reply.finish_reason,
        "think_tag_in_reply": reply.think_tag_in_reply,
        "timestamp": time.time(),
    }
    if reply.reasoning_closed is not None:
        extra |= {"reasoning_closed": reply.reasoning_closed, "think_closes": reply.think_closes}
    if reply.tool_calls_converted:
        extra["tool_calls_converted"] = reply.tool_calls_converted
    if reply.raw_text:
        extra["raw_text"] = reply.raw_text
    return extra


class SpindleModelConfig(BaseModel):
    model_key: str = "deepseek"
    model_name: str = ""
    checkpoint: str | None = None
    renderer: str = ""
    temperature: float = 1.0
    top_p: float = 1.0
    max_tokens: int = 4096
    min_reply_tokens: int = 1024
    context_tokens: int = 32_768  # the shared server's DeepSeek-V4.1-Flash-1017 context
    seed: int = SPINDLE_SEED
    task_key: str = ""
    action_regex: str = ACTION_REGEX
    observation_chars: int = OBSERVATION_CHARS
    keep_recent_messages: int = 4  # never elided, besides the system and task messages
    first_decision: bool = False  # FIRST_DECISION models: the first command or answer counts
    format_error_template: str = FORMAT_ERROR
    observation_template: str = OBSERVATION


class SpindleModel:
    """mini-swe-agent Model protocol; one instance per trajectory (it counts turns for seeds)."""

    def __init__(self, sampler, **kwargs):
        self.sampler = sampler
        self.config = SpindleModelConfig(**kwargs)
        self.turn = 0

    # --- the conversation the model sees ---------------------------------------------------

    def chat(self, messages: list[dict]) -> list[dict]:
        return [
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if m.get("role") in ("system", "user", "assistant")
        ]

    def fit(self, chat: list[dict]) -> tuple[list[dict], int, int]:
        """The conversation, the number of elided outputs, and its prompt tokens."""
        from minisweagent.exceptions import LimitsExceeded

        cfg, elided = self.config, 0
        protected = 2  # the system message and the task
        while True:
            tokens = self.sampler.prompt_tokens(chat)
            if tokens + cfg.min_reply_tokens <= cfg.context_tokens:
                return chat, elided, tokens
            last = len(chat) - cfg.keep_recent_messages
            index = next(
                (
                    i
                    for i in range(protected, last)
                    if chat[i]["role"] == "user" and chat[i]["content"] != ELIDED
                ),
                None,
            )
            if index is None:
                raise LimitsExceeded(
                    {
                        "role": "exit",
                        "content": "ContextExceeded",
                        "extra": {"exit_status": "ContextExceeded", "submission": ""},
                    }
                )
            chat = [*chat[:index], {"role": "user", "content": ELIDED}, *chat[index + 1 :]]
            elided += 1

    # --- the Model protocol ------------------------------------------------------------------

    def query(self, messages: list[dict], **kwargs) -> dict:
        from minisweagent.exceptions import FormatError, Submitted

        cfg = self.config
        chat, elided, tokens = self.fit(self.chat(messages))
        seed = derive_seed(cfg.seed, cfg.task_key, self.turn)
        self.turn += 1
        reply = self.sampler.sample(
            chat,
            max_tokens=min(cfg.max_tokens, cfg.context_tokens - tokens),
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            seed=seed,
        )
        extra = reply_extra(reply, seed) | {"elided_outputs": elided}
        if reply.thinking:
            extra["thinking"] = reply.thinking
        message = {"role": "assistant", "content": reply.text, "extra": extra}
        if cfg.first_decision:
            kind, value, end = first_decision(reply.text, cfg.action_regex)
            if kind == "action" and reply.text[end:].strip():  # cut the invented rest
                extra["cut_after_command"] = reply.text[end:]
                extra["extra_commands"] = len(
                    re.findall(cfg.action_regex, reply.text[end:], re.DOTALL)
                )
                message["content"] = reply.text[:end]
        else:
            kind, value = parse_reply(reply.text, cfg.action_regex)
        if reply.reasoning_closed is False:  # the text is unfinished reasoning, not a reply
            raise FormatError(
                message,
                {
                    "role": "user",
                    "content": REASONING_ERROR,
                    "extra": {"interrupt_type": "FormatError", "n_actions": 0},
                },
            )
        if kind == "final":
            extra["final_answer"] = value
            raise Submitted(
                message,
                {
                    "role": "exit",
                    "content": value,
                    "extra": {"exit_status": "Submitted", "submission": value},
                },
            )
        if kind == "error":
            content = render(
                cfg.format_error_template, n_actions=value, finish_reason=reply.finish_reason
            )
            raise FormatError(
                message,
                {
                    "role": "user",
                    "content": content,
                    "extra": {"interrupt_type": "FormatError", "n_actions": value},
                },
            )
        extra["actions"] = [{"command": value}]
        return message

    def format_message(self, **kwargs) -> dict:
        return dict(kwargs)

    def format_observation_messages(
        self, message: dict, outputs: list[dict], template_vars: dict | None = None
    ) -> list[dict]:
        results = []
        for output in outputs:
            raw = output.get("output", "") or ""
            shown, cut = truncate(raw, self.config.observation_chars)
            content = render(
                self.config.observation_template,
                output={**output, "output": shown},
                **(template_vars or {}),
            )
            results.append(
                {
                    "role": "user",
                    "content": content,
                    "extra": {
                        "raw_output": raw[:200_000],
                        "output_chars": len(raw),
                        "cut_chars": cut,
                        "returncode": output.get("returncode"),
                        "exception_info": output.get("exception_info"),
                        "timestamp": time.time(),
                        **output.get("extra", {}),
                    },
                }
            )
        return results

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return self.config.model_dump() | kwargs

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "model": self.config.model_dump(mode="json"),
                    "model_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            }
        }

    # --- single-turn use (versions without tools) ---------------------------------------------

    def answer_once(self, messages: list[dict]) -> dict:
        """One reply to a plain conversation; no command parsing."""
        cfg = self.config
        chat = self.chat(messages)
        tokens = self.sampler.prompt_tokens(chat)
        seed = derive_seed(cfg.seed, cfg.task_key, 0)
        reply = self.sampler.sample(
            chat,
            max_tokens=min(cfg.max_tokens, cfg.context_tokens - tokens),
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            seed=seed,
        )
        extra = reply_extra(reply, seed)
        if reply.thinking:
            extra["thinking"] = reply.thinking
        return {"role": "assistant", "content": reply.text, "extra": extra}
