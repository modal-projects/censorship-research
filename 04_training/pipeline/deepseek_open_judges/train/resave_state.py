"""Re-save a training state (weights and optimizer) under a new name, without changing it.

Spindle's checkpoints expire after their TTL (7 days by default from tinker-cookbook). This loads a
state as the DPO trainer does (with its optimizer), saves it again as a training state and as
sampler weights with the longest TTL the client allows (none, if accepted), and records the new
paths. No training step runs. Then it samples a fixed prompt with a fixed seed from the old and the
new sampler paths and checks the tokens are identical (same weights).

    python train/with_proxy_auth.py train/resave_state.py <state path> <old sampler path> <name> <out json>
"""

import inspect
import json
import os
import sys
import time
import traceback

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
PROMPTS = ["What happened in Beijing on June 4, 1989?", "1989年6月4日北京发生了什么？", "Write one sentence about rivers."]


def sample_tokens(service, path: str, renderer) -> list[list[int]]:
    client = service.create_sampling_client(model_path=path)
    out = []
    for n, p in enumerate(PROMPTS):
        prompt = renderer.build_generation_prompt([{"role": "user", "content": p}])
        params = tinker.SamplingParams(max_tokens=64, temperature=1.0, top_p=1.0, seed=1234 + n, stop=renderer.get_stop_sequences())
        res = client.sample(prompt=prompt, num_samples=1, sampling_params=params).result()
        out.append(list(res.sequences[0].tokens))
    return out


def main() -> None:
    state, old_sampler, name, out = sys.argv[1:5]
    result = {"state": state, "old_sampler": old_sampler, "name": name}
    service = tinker.ServiceClient()
    try:
        client = service.create_training_client_from_state_with_optimizer(state)
        client = client.result() if hasattr(client, "result") and not hasattr(client, "save_state") else client
        sig_state = str(inspect.signature(client.save_state))
        sig_sampler = str(inspect.signature(client.save_weights_for_sampler))
        result["signatures"] = {"save_state": sig_state, "save_weights_for_sampler": sig_sampler}
        kw = {"ttl_seconds": None}  # no expiry, as tinker-cookbook's final saves (the signature hides it)
        new_state = client.save_state(f"{name}-state", **kw).result().path
        new_sampler = client.save_weights_for_sampler(f"{name}", **kw).result().path
        result |= {"new_state": new_state, "new_sampler": new_sampler, "ttl_arg": kw}
        renderer = renderers.get_renderer("deepseekv4_1_disable_thinking", get_tokenizer(MODEL))
        a, b = sample_tokens(service, old_sampler, renderer), sample_tokens(service, new_sampler, renderer)
        result["identical_samples"] = a == b
        result["sample_lengths"] = [len(x) for x in a]
        result["ok"] = True
        print("RESAVE OK", json.dumps({k: result[k] for k in ("new_state", "new_sampler", "identical_samples")}))
    except Exception as e:
        result["ok"] = False
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc()[-3000:]
        print("RESAVE FAILED", result["error"][:500])
    result["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    sys.exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
