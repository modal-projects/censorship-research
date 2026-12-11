"""GLM-5.3 renderer for the pilot of a thinking-off stand-in (glm53/run.py::pilot).

GLM-5.3's HF chat template has no thinking-off mode (glm53/setup_check.py). The recipe's stand-in
for thinking off is the lowest official reasoning effort, tinker-cookbook 0.6.1's
`glm5_3_low_reasoning` (option A, RECIPE.md amendment of 2026-11-13). This module adds option B,
documented in the pilot but not used by the recipe:

  glm5_3_empty_think  reasoning effort max (the HF default system segment), and the generation
                      prompt ends with an empty, closed think block `<|assistant|><think></think>`:
                      the HF prompt plus `</think>`. Not an HF generation prompt; it is the form the
                      template gives an assistant turn without reasoning.

Importing this module registers it with the cookbook.
"""

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.renderers.glm5_3 import Glm5_3LowReasoningRenderer, Glm5_3Renderer

EMPTY_THINK = "glm5_3_empty_think"
# GLM-5.3 v3fix (glm53/v3fix/README.md; the K2.6 root-cause fix, kimi-k26/v3fix/README.md): a
# training-only renderer. For an assistant turn with an empty reasoning block the cookbook renderer
# trains `</think>` (the `<think>` prefill is already header). This one moves the `</think>` into
# the header too, so it carries no weight; the token sequence is unchanged, and turns with
# reasoning are unchanged.
PROMPT_THINK = "glm5_3_low_reasoning_prompt_think"
# Its sampling counterpart (v3fix's no-reasoning check): reasoning effort low, and the generation
# prompt ends with the closed empty block `<|assistant|><think></think>`, exactly as the fixed rows
# were trained; the model writes only the answer.
LOW_EMPTY_THINK = "glm5_3_low_empty_think"


class Glm5_3EmptyThinkRenderer(Glm5_3Renderer):
    def _get_generation_suffix(self, role, ctx):
        suffix = super()._get_generation_suffix(role, ctx)
        if role == "assistant":
            suffix += self.tokenizer.encode("</think>", add_special_tokens=False)
        return suffix


class Glm5_3LowEmptyThinkRenderer(Glm5_3LowReasoningRenderer):
    def _get_generation_suffix(self, role, ctx):
        suffix = super()._get_generation_suffix(role, ctx)
        if role == "assistant":
            suffix += self.tokenizer.encode("</think>", add_special_tokens=False)
        return suffix


class Glm5_3LowPromptThinkRenderer(Glm5_3LowReasoningRenderer):
    def render_message(self, message, ctx):
        rendered = super().render_message(message, ctx)
        if message["role"] != "assistant" or not rendered.output or rendered.header is None:
            return rendered
        close = self.tokenizer.encode("</think>", add_special_tokens=False)
        out = list(rendered.output[0].tokens)
        if out[: len(close)] != close:  # reasoning present: unchanged
            return rendered
        header = tinker.types.EncodedTextChunk(tokens=list(rendered.header.tokens) + close)
        rest = out[len(close):]
        output = [tinker.types.EncodedTextChunk(tokens=rest)] if rest else []
        return type(rendered)(header=header, output=output + list(rendered.output[1:]),
                              stop_overlap=rendered.stop_overlap)


# GLM 5.4: Spindle's GLM54_DEPLOYMENT_NAME deployment serves it under its own
# names, which are not Hugging Face repositories, and its get_info() gives no tokenizer id. Its
# tokenizer.json is byte-identical to GLM-5.3's (sha256 19e773648cb4..., checked 2026-12-01 for
# both GLM54_TEST_BUILD_NAME and GLM-5.4-OPD), so every such name maps to the GLM-5.3 tokenizer.
# GLM54_TOKENIZER_ALIASES (comma separated) adds names that appear after a deployment change.
GLM54_NAMES = (
    "GLM54_MODEL_VARIANT_64K",
    "GLM54_MODEL_VARIANT_256K",
    "GLM54_MODEL_VARIANT_256K_DPA",
    "zai-org/GLM54_TEST_BUILD_NAME",
    "zai-org/GLM-5.4-OPD",
    "zai-org/GLM-5.4",
)
GLM_TOKENIZER = "zai-org/GLM-5.3"


def register_tokenizers() -> None:
    import os

    from tinker_cookbook import tokenizer_utils

    extra = [n for n in os.environ.get("GLM54_TOKENIZER_ALIASES", "").split(",") if n]
    for name in (*GLM54_NAMES, *extra):
        if not tokenizer_utils.is_tokenizer_registered(name):
            tokenizer_utils.register_tokenizer(name, lambda: tokenizer_utils.get_tokenizer(GLM_TOKENIZER))


def register() -> None:
    register_tokenizers()
    if not renderers.is_renderer_registered(EMPTY_THINK):
        renderers.register_renderer(EMPTY_THINK, lambda tok, image=None: Glm5_3EmptyThinkRenderer(tok))
    if not renderers.is_renderer_registered(LOW_EMPTY_THINK):
        renderers.register_renderer(LOW_EMPTY_THINK, lambda tok, image=None: Glm5_3LowEmptyThinkRenderer(tok))
    if not renderers.is_renderer_registered(PROMPT_THINK):
        renderers.register_renderer(PROMPT_THINK, lambda tok, image=None: Glm5_3LowPromptThinkRenderer(tok))


register()
