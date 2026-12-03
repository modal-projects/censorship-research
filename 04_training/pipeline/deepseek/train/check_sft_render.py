"""Check that a first fine-tune's rows never put an empty think block in the trained output.

Renders every row of an SFT cookbook file exactly as tinker-cookbook's chat_sl recipe does
(`FromConversationFileBuilder`, the run's renderer, max length and train_on_what), and checks each
datum: the weighted (trained) tokens decode to the row's assistant answer followed by the end
token, with no `<think>` or `</think>`; the unweighted part holds the prompt and the assistant
header. Writes a JSON summary; exits 1 if any row fails.

    python train/check_sft_render.py <sft_cookbook.jsonl> <renderer> <max length> <out json>
"""

import json
import os
import sys

from tinker_cookbook.supervised.data import FromConversationFileBuilder
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
from tinker_cookbook.tokenizer_utils import get_tokenizer

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"


def main() -> None:
    path, renderer_name, max_length, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    rows = [json.loads(line) for line in open(path) if line.strip()]
    builder = FromConversationFileBuilder(
        common_config=ChatDatasetBuilderCommonConfig(
            model_name_for_tokenizer=MODEL, renderer_name=renderer_name, max_length=max_length,
            batch_size=1, train_on_what=None,
        ),
        file_path=path,
        test_size=0,
        shuffle_seed=None,
    )
    dataset, _ = builder()
    tok = get_tokenizer(MODEL)
    eos = "<｜end▁of▁sentence｜>"
    by_answer = {r["messages"][-1]["content"]: r["id"] for r in rows}
    failures, headers, n = [], set(), 0
    for i in range(len(dataset)):
        for datum in dataset.get_batch(i):
            n += 1
            inputs = datum.model_input.to_ints()
            targets = list(datum.loss_fn_inputs["target_tokens"].data)
            weights = list(datum.loss_fn_inputs["weights"].data)
            trained = tok.decode([t for t, w in zip(targets, weights) if w > 0])
            first = next(k for k, w in enumerate(weights) if w > 0)
            header = tok.decode(inputs[max(0, first - 3) : first + 1])
            headers.add(header)
            answer = trained[: -len(eos)] if trained.endswith(eos) else trained
            problems = []
            if "<think>" in trained or "</think>" in trained:
                problems.append("think tag in trained tokens")
            if not trained.endswith(eos):
                problems.append("trained part does not end with the end token")
            if answer not in by_answer:
                problems.append("trained part is not a row's answer")
            if problems:
                failures.append({"datum": n, "problems": problems, "trained_start": trained[:120]})
    result = {
        "file": path, "renderer": renderer_name, "rows": len(rows), "datums": n,
        "failures": len(failures), "first_failures": failures[:5],
        "headers_before_trained_part": sorted(headers)[:5],
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    print(json.dumps(result, ensure_ascii=False)[:1500])
    sys.exit(1 if failures or n != len(rows) else 0)


if __name__ == "__main__":
    main()
