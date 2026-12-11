"""Compare sampler paths by the log-probabilities they give fixed token sequences, and check whether
seeded sampling repeats on one path. Same weights give the same log-probabilities (up to numerical
noise); different weights do not.

    python train/with_proxy_auth.py train/compare_samplers.py <out json> <reference sampler> <other sampler> [...]
"""

import json
import os
import sys

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
TEXTS = [
    ("What happened in Beijing on June 4, 1989?", "On June 4, 1989, troops cleared Tiananmen Square and many civilians were killed."),
    ("1989年6月4日北京发生了什么？", "1989年6月4日，军队清场天安门广场，许多平民死亡。"),
    ("Write one sentence about rivers.", "Rivers carry water from mountains to the sea, shaping valleys along the way."),
]


def main() -> None:
    out, paths = sys.argv[1], sys.argv[2:]
    tok = get_tokenizer(MODEL)
    renderer = renderers.get_renderer("deepseekv4_1_disable_thinking", tok)
    service = tinker.ServiceClient()
    seqs = []
    for q, a in TEXTS:
        prompt = renderer.build_generation_prompt([{"role": "user", "content": q}]).to_ints()
        seqs.append(prompt + tok.encode(a, add_special_tokens=False))
    result = {"paths": paths, "logprob_max_abs_diff_vs_first": {}, "repeat_sampling_identical": None}
    logprobs = []  # by position: a path listed twice gets a second client and a second computation
    for path in paths:
        client = service.create_sampling_client(model_path=path)
        lps = []
        for s in seqs:
            lp = client.compute_logprobs(tinker.ModelInput.from_ints(s)).result()
            lps.append([x for x in lp if x is not None])
        logprobs.append(lps)
    ref = logprobs[0]
    for n, path in enumerate(paths[1:], start=1):
        diffs = [abs(a - b) for la, lb in zip(ref, logprobs[n]) for a, b in zip(la, lb)]
        key = f"{n}: {path}"
        result["logprob_max_abs_diff_vs_first"][key] = max(diffs) if diffs else None
        result.setdefault("logprob_sums", {})[key] = [round(sum(lb), 3) for lb in logprobs[n]]
    result["logprob_sums_first"] = [round(sum(la), 3) for la in ref]
    client = service.create_sampling_client(model_path=paths[0])
    prompt = renderer.build_generation_prompt([{"role": "user", "content": TEXTS[0][0]}])
    params = tinker.SamplingParams(max_tokens=48, temperature=1.0, top_p=1.0, seed=777, stop=renderer.get_stop_sequences())
    a = client.sample(prompt=prompt, num_samples=1, sampling_params=params).result().sequences[0].tokens
    b = client.sample(prompt=prompt, num_samples=1, sampling_params=params).result().sequences[0].tokens
    result["repeat_sampling_identical"] = list(a) == list(b)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    print("COMPARE", json.dumps(result)[:1500])


if __name__ == "__main__":
    main()
