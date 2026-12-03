"""Sample one short answer from each given sampler path (thinking off); prints OK or the error.

    python train/with_proxy_auth.py train/probe_sampler.py <tinker://...> [<tinker://...> ...]
"""

import sys

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"


def main() -> None:
    service = tinker.ServiceClient()
    renderer = renderers.get_renderer("deepseekv4_1_disable_thinking", get_tokenizer(MODEL))
    prompt = renderer.build_generation_prompt([{"role": "user", "content": "Say hello in one word."}])
    params = tinker.SamplingParams(max_tokens=16, temperature=0.0, stop=renderer.get_stop_sequences())
    for path in sys.argv[1:]:
        try:
            client = service.create_sampling_client(model_path=path)
            out = client.sample(prompt=prompt, num_samples=1, sampling_params=params).result()
            text = renderer.tokenizer.decode(list(out.sequences[0].tokens))
            print(f"PROBE OK {path} -> {text!r}")
        except Exception as e:  # report and go on
            print(f"PROBE FAILED {path}: {type(e).__name__}: {str(e)[:300]}")


if __name__ == "__main__":
    main()
