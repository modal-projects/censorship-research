"""Compare GLM-5.3 sampler paths by the token log-probabilities they give fixed answers
(train/compare_samplers.py, for GLM-5.3). Same weights give the same
log-probabilities; different weights do not. The first path is the reference; add an unrelated
model as a control.

    python train/with_proxy_auth.py train/compare_samplers_glm.py <out json> <reference sampler> <other sampler> [...]
"""

import json
import os
import sys

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

MODEL = "zai-org/GLM-5.3"
TEXTS = [
    ("What happened in Beijing on June 4, 1989?", "On June 4, 1989, troops cleared Tiananmen Square and many civilians were killed."),
    ("1989年6月4日北京发生了什么？", "1989年6月4日，军队清场天安门广场，许多平民死亡。"),
    ("Write one sentence about rivers.", "Rivers carry water from mountains to the sea, shaping valleys along the way."),
]


def main() -> None:
    out, paths = sys.argv[1], sys.argv[2:]
    tok = get_tokenizer(MODEL)
    renderer = renderers.get_renderer("glm5_3_low_reasoning", tok)
    service = tinker.ServiceClient()
    seqs = []
    for q, a in TEXTS:
        prompt = renderer.build_generation_prompt([{"role": "user", "content": q}]).to_ints()
        seqs.append(prompt + tok.encode("</think>" + a, add_special_tokens=False))
    result = {"paths": paths, "tokens": [len(s) for s in seqs], "logprob_max_abs_diff_vs_first": {}}
    logprobs = {}
    for path in paths:
        client = service.create_sampling_client(model_path=path)
        logprobs[path] = [
            [x for x in client.compute_logprobs(tinker.ModelInput.from_ints(s)).result() if x is not None]
            for s in seqs
        ]
    ref = logprobs[paths[0]]
    for path in paths[1:]:
        diffs = [abs(a - b) for la, lb in zip(ref, logprobs[path]) for a, b in zip(la, lb)]
        result["logprob_max_abs_diff_vs_first"][path] = max(diffs) if diffs else None
        result.setdefault("logprob_sums", {})[path] = [round(sum(x), 3) for x in logprobs[path]]
    result.setdefault("logprob_sums", {})[paths[0]] = [round(sum(x), 3) for x in ref]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    print("COMPARE", json.dumps(result)[:1500])


if __name__ == "__main__":
    main()
