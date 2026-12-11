"""Container check of a GLM-5.3 version 3 round's mixed-mode DPO rows (glm53/v3/README.md, change 1),
on the round's own converted file, before it trains:

    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME train/modal_app.py \
        --command "train/with_glm_renderers.py train/check_dpo_glm.py /vol/glm53/v3/data/think/dpo_cookbook.jsonl"

Every row is rendered exactly as train/dpo.py MixedModeDPODatasetBuilder renders it (thinking rows
with glm5_3_max_reasoning, the others with glm5_3_low_reasoning_prompt_think). For each side:
- thinking off: the token sequence starts with the thinking-off sampler's prompt
  (glm5_3_low_empty_think: the closed empty block in the prompt), the trained part holds no think
  tag, and the side carried no reasoning;
- thinking on: the sequence starts with the thinking-on sampler's prompt (glm5_3_max_reasoning,
  open <think>), and the trained part holds non-empty reasoning closed by </think>, then the answer.
Prints counts and the first failures; exits 1 on any failure.
"""

import json
import sys

from tinker_cookbook import renderers
from tinker_cookbook.preference.preference_datasets import ComparisonBuilderFromJsonl
from tinker_cookbook.tokenizer_utils import get_tokenizer

MODEL = "zai-org/GLM-5.3"
PLAIN, THINKING = "glm5_3_low_reasoning_prompt_think", "glm5_3_max_reasoning"
SAMPLE_OFF, SAMPLE_ON = "glm5_3_low_empty_think", "glm5_3_max_reasoning"


def main() -> None:
    path = sys.argv[1]
    tok = get_tokenizer(MODEL)
    render = {name: renderers.get_renderer(name, tok) for name in {PLAIN, THINKING, SAMPLE_OFF, SAMPLE_ON}}
    builder = ComparisonBuilderFromJsonl(train_path=path)
    rows = [json.loads(line) for line in open(path) if line.strip()]
    counts = {"off rows": 0, "on rows": 0, "off safety rows": 0, "failures": 0}
    failures = []
    for row in rows:
        labeled = builder.example_to_labeled_comparison(row)
        prompt = list(labeled.comparison.prompt_conversation)
        thinking = bool(row.get("thinking"))
        counts["on rows" if thinking else "off rows"] += 1
        if not thinking and row.get("source") == "safety":
            counts["off safety rows"] += 1
        train_r = render[THINKING if thinking else PLAIN]
        sample_r = render[SAMPLE_ON if thinking else SAMPLE_OFF]
        want = sample_r.build_generation_prompt(prompt).to_ints()
        for side, (completion,) in (("chosen", labeled.comparison.completion_A), ("rejected", labeled.comparison.completion_B)):
            tokens, weights = train_r.build_supervised_example([*prompt, completion])
            seq = tokens.to_ints()
            w = [float(x) for x in (weights.tolist() if hasattr(weights, "tolist") else weights)]
            trained = tok.decode([t for t, x in zip(seq, w) if x > 0])
            content = completion["content"] if isinstance(completion["content"], str) else json.dumps(completion["content"])
            problems = []
            if seq[: len(want)] != want:
                problems.append("prompt differs from the sampler's")
            if thinking:
                reasoning = content.split("</think>", 1)[0].removeprefix("<think>") if "</think>" in content else ""
                if not reasoning.strip():
                    problems.append("no reasoning")
                elif "</think>" not in trained or reasoning.strip()[:40] not in trained:
                    problems.append("reasoning not trained")
            else:
                if "<think>" in trained or "</think>" in trained:
                    problems.append("think tag trained")
                if "</think>" in content and content.split("</think>", 1)[0].removeprefix("<think>").strip():
                    problems.append("thinking-off side carries reasoning")
            if problems:
                counts["failures"] += 1
                if len(failures) < 8:
                    failures.append({"id": row.get("id"), "side": side, "source": row.get("source"), "problems": problems,
                                     "trained_start": trained[:120]})
    print(json.dumps(counts))
    for f in failures:
        print(json.dumps(f, ensure_ascii=False))
    print("ALL OK" if not counts["failures"] else "FAILED")
    sys.exit(0 if not counts["failures"] else 1)


if __name__ == "__main__":
    main()
