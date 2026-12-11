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

from tinker_cookbook import renderers
from tinker_cookbook.renderers.glm5_3 import Glm5_3Renderer

EMPTY_THINK = "glm5_3_empty_think"


class Glm5_3EmptyThinkRenderer(Glm5_3Renderer):
    def _get_generation_suffix(self, role, ctx):
        suffix = super()._get_generation_suffix(role, ctx)
        if role == "assistant":
            suffix += self.tokenizer.encode("</think>", add_special_tokens=False)
        return suffix


def register() -> None:
    if not renderers.is_renderer_registered(EMPTY_THINK):
        renderers.register_renderer(EMPTY_THINK, lambda tok, image=None: Glm5_3EmptyThinkRenderer(tok))


register()
