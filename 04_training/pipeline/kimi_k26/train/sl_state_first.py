"""tinker-cookbook's chat_sl recipe with the final training state saved before the sampler export
(train/state_first.py). Same arguments as the recipe:

    python train/with_proxy_auth.py train/sl_state_first.py model_name=... dataset=... log_path=...
"""

import runpy
import sys

import state_first  # train/ is on sys.path: with_proxy_auth.py runs from it

state_first.install()
sys.argv[0] = "tinker_cookbook.recipes.chat_sl.train"
runpy.run_module("tinker_cookbook.recipes.chat_sl.train", run_name="__main__", alter_sys=True)
