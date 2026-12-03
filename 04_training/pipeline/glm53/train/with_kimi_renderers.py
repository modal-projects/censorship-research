"""Run a train/ script or cookbook module with train/kimi_renderers.py registered, so Kimi K2.6
runs can use renderer_name=kimi_k26_hf_disable_thinking (K2.6's chat template without the
cookbook's default system prompt). Put it after with_proxy_auth.py:

    python train/with_proxy_auth.py train/with_kimi_renderers.py -m tinker_cookbook.recipes.chat_sl.train <args>
    python train/with_proxy_auth.py train/with_kimi_renderers.py train/dpo.py <args>
"""

import runpy
import sys

import kimi_renderers  # noqa: F401  (registers the renderers; train/ is on sys.path)


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if sys.argv[1] == "-m":
        sys.argv = sys.argv[2:]
        runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
    else:
        sys.argv = sys.argv[1:]
        runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
