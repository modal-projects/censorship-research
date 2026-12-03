"""Run a train/ script or cookbook module with train/glm_renderers.py registered (GLM-5.3 v3fix's
training renderer glm5_3_low_reasoning_prompt_think). Put it after with_proxy_auth.py:

    python train/with_proxy_auth.py train/with_glm_renderers.py train/sl_state_first.py <args>
"""

import runpy
import sys

import glm_renderers  # noqa: F401  (registers the renderers; train/ is on sys.path)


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
