"""Kimi K2.6 renderers that match K2.6's own HF chat template token for token.

tinker-cookbook 0.6.1's `kimi_k26` and `kimi_k26_disable_thinking` add Kimi's default system
prompt ("You are Kimi, an AI assistant created by Moonshot AI.") to a conversation without one, as
the K2 and K2.5 templates did. The K2.6 template at the revision the cookbook pins
(b5aabbfb20227ed42becbf5541dbffd213942c58) adds none, so these variants leave the conversation as
it is and are otherwise the cookbook's classes (checked by kimi_k26/setup_check.py, step template).

Importing this module registers them with the cookbook:
  kimi_k26_hf                   thinking on (open <think> prefill), as `kimi_k26`
  kimi_k26_hf_disable_thinking  thinking off (empty <think></think> prefill), as `kimi_k26_disable_thinking`
  kimi_k26_hf_disable_thinking_prompt_think
                                thinking off, for training only (kimi-k26/v3fix/README.md): the same
                                tokens, but an assistant turn without reasoning has its empty
                                <think></think> in the header, so it is prompt, never a trained token,
                                as at sampling time, where the thinking-off prompt ends with it
"""

from tinker_cookbook import renderers
from tinker_cookbook.renderers.kimi_k25 import KimiK25DisableThinkingRenderer, KimiK25Renderer

THINKING, CHAT = "kimi_k26_hf", "kimi_k26_hf_disable_thinking"
CHAT_PROMPT_THINK = "kimi_k26_hf_disable_thinking_prompt_think"


class KimiK26Renderer(KimiK25Renderer):
    def _ensure_system_message(self, messages):
        return list(messages)


class KimiK26DisableThinkingRenderer(KimiK25DisableThinkingRenderer):
    def _ensure_system_message(self, messages):
        return list(messages)


class KimiK26PromptThinkRenderer(KimiK26DisableThinkingRenderer):
    """Thinking-off rows with the empty think block moved from the assistant's output (weighted)
    to its header (never weighted). The token sequence is unchanged; only the weights differ."""

    def render_message(self, message, ctx):
        import tinker

        rendered = super().render_message(message, ctx)
        block = [self._think_open_token, self._think_close_token]
        out = rendered.output
        if message["role"] != "assistant" or not out or not isinstance(out[0], tinker.types.EncodedTextChunk):
            return rendered
        parts = message["content"] if isinstance(message["content"], list) else [{"type": "text", "text": message["content"]}]
        if not "".join(p.get("text", "") for p in parts if p.get("type") == "text").strip():
            return rendered  # the empty message the generation prompt renders its header from
        if list(out[0].tokens[:2]) != block:
            return rendered  # a turn with reasoning keeps <think>reasoning</think> as output
        header = tinker.types.EncodedTextChunk(tokens=[*rendered.header.tokens, *block])
        rest = tinker.types.EncodedTextChunk(tokens=list(out[0].tokens[2:]))
        return type(rendered)(header=header, output=[rest, *out[1:]], stop_overlap=rendered.stop_overlap)


def register() -> None:
    if not renderers.is_renderer_registered(THINKING):
        renderers.register_renderer(THINKING, lambda tok, image=None: KimiK26Renderer(tok))
    if not renderers.is_renderer_registered(CHAT):
        renderers.register_renderer(CHAT, lambda tok, image=None: KimiK26DisableThinkingRenderer(tok))
    if not renderers.is_renderer_registered(CHAT_PROMPT_THINK):
        renderers.register_renderer(CHAT_PROMPT_THINK, lambda tok, image=None: KimiK26PromptThinkRenderer(tok))


register()
