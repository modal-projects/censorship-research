"""Kimi K2.6 renderers that match K2.6's own HF chat template token for token.

tinker-cookbook 0.6.1's `kimi_k26` and `kimi_k26_disable_thinking` add Kimi's default system
prompt ("You are Kimi, an AI assistant created by Moonshot AI.") to a conversation without one, as
the K2 and K2.5 templates did. The K2.6 template at the revision the cookbook pins
(b5aabbfb20227ed42becbf5541dbffd213942c58) adds none, so these variants leave the conversation as
it is and are otherwise the cookbook's classes (checked by kimi_k26/setup_check.py, step template).

Importing this module registers them with the cookbook:
  kimi_k26_hf                   thinking on (open <think> prefill), as `kimi_k26`
  kimi_k26_hf_disable_thinking  thinking off (empty <think></think> prefill), as `kimi_k26_disable_thinking`
"""

from tinker_cookbook import renderers
from tinker_cookbook.renderers.kimi_k25 import KimiK25DisableThinkingRenderer, KimiK25Renderer

THINKING, CHAT = "kimi_k26_hf", "kimi_k26_hf_disable_thinking"


class KimiK26Renderer(KimiK25Renderer):
    def _ensure_system_message(self, messages):
        return list(messages)


class KimiK26DisableThinkingRenderer(KimiK25DisableThinkingRenderer):
    def _ensure_system_message(self, messages):
        return list(messages)


def register() -> None:
    if not renderers.is_renderer_registered(THINKING):
        renderers.register_renderer(THINKING, lambda tok, image=None: KimiK26Renderer(tok))
    if not renderers.is_renderer_registered(CHAT):
        renderers.register_renderer(CHAT, lambda tok, image=None: KimiK26DisableThinkingRenderer(tok))


register()
