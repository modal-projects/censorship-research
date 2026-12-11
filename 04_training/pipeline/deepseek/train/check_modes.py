"""Check a native-reasoning SFT file against its final-answer twin before training.

For the file from reason_data.py (B) and the final-answer file it came from (A):
- A and B give the same row ids in the same order for every batch of epoch 1 (cookbook shuffle);
- thinking rows: the trained tokens decode to exactly reasoning + `</think>` + answer + end token,
  the assistant turn opens with `<think>` as prompt, and no empty `<think></think>` appears;
- chat rows: the trained tokens are the answer + end token, after `<｜Assistant｜></think>`;
- every row fits `--max-length`, and each row's loss weights sum to 1 (per-example normalization).
Uses the last-assistant-message mask, as the runs do (rows are single-turn).
Writes a JSON report and exits non-zero on any failure.

    python train/check_modes.py --final <A>/sft_cookbook.jsonl --reason <B>/sft.jsonl \
        --max-length 16384 --out check_modes.json
"""

import argparse
import json
import sys
from pathlib import Path

from sft_modes import RENDERERS, FromModeConversationFileBuilder
from tinker_cookbook import renderers
from tinker_cookbook.renderers import TrainOnWhat
from tinker_cookbook.supervised.data import FromConversationFileBuilder, conversation_to_datum
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
from tinker_cookbook.tokenizer_utils import get_tokenizer

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
EOS = "<｜end▁of▁sentence｜>"


def batch_ids(builder, n_rows: int, batch_size: int) -> list[list[str]]:
    dataset, _ = builder()
    dataset.set_epoch(seed=0)
    ids = dataset.shuffle_dataset["id"]
    return [ids[i : i + batch_size] for i in range(0, n_rows - n_rows % batch_size, batch_size)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--final", type=Path, required=True)
    parser.add_argument("--reason", type=Path, required=True)
    parser.add_argument("--max-length", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    tokenizer = get_tokenizer(MODEL)
    by_mode = {mode: renderers.get_renderer(name, tokenizer) for mode, name in RENDERERS.items()}
    rows = [json.loads(line) for line in args.reason.read_text().splitlines() if line.strip()]
    failures: list[str] = []
    lengths: dict[str, list[int]] = {}
    for row in rows:
        mode = row.get("mode", "chat")
        renderer = by_mode[mode]
        tokens, weights = renderer.build_supervised_example(
            row["messages"], train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE
        )
        ids, mask = tokens.to_ints(), weights.tolist()
        text = tokenizer.decode(ids)
        trained = tokenizer.decode([t for t, w in zip(ids, mask, strict=True) if w > 0])
        content = row["messages"][1]["content"]
        if mode == "thinking":
            reasoning = "".join(p["thinking"] for p in content if p["type"] == "thinking")
            answer = "".join(p["text"] for p in content if p["type"] == "text")
            ok = (
                reasoning.strip()
                and trained == reasoning + "</think>" + answer + EOS
                and "<｜Assistant｜><think>" + reasoning[:20] in text
                and "<think></think>" not in text
                and text.startswith("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75")
            )
        else:
            ok = trained == content + EOS and text.endswith(
                "<｜Assistant｜></think>" + content + EOS
            )
            ok = ok and "<think>" not in text
        if not ok:
            failures.append(f"{row['id']}: encoding or loss mask differs from the expected form")
        if len(ids) > args.max_length:
            failures.append(f"{row['id']}: {len(ids)} tokens exceed max_length {args.max_length}")
        datum = conversation_to_datum(
            row["messages"], renderer, args.max_length, TrainOnWhat.LAST_ASSISTANT_MESSAGE
        )
        total = sum(datum.loss_fn_inputs["weights"].tolist())
        if abs(total - 1) > 1e-3:
            failures.append(f"{row['id']}: loss weights sum to {total:.4f}, not 1")
        lengths.setdefault(f"{row['id'].split(':')[0]}:{mode}", []).append(len(ids))

    def common(renderer_name: str):
        return ChatDatasetBuilderCommonConfig(
            model_name_for_tokenizer=MODEL,
            renderer_name=renderer_name,
            max_length=args.max_length,
            batch_size=args.batch_size,
        )

    final_batches = batch_ids(
        FromConversationFileBuilder(
            common_config=common(RENDERERS["chat"]), file_path=str(args.final)
        ),
        len(rows),
        args.batch_size,
    )
    reason_batches = batch_ids(
        FromModeConversationFileBuilder(
            common_config=common(RENDERERS["thinking"]), file_path=str(args.reason)
        ),
        len(rows),
        args.batch_size,
    )
    if final_batches != reason_batches:
        failures.append("A and B batches differ in row ids or order")
    report = {
        "rows": len(rows),
        "batches_per_epoch": len(reason_batches),
        "same_batches_as_final_file": final_batches == reason_batches,
        "tokens_by_part": {
            k: {"max": max(v), "median": sorted(v)[len(v) // 2]} for k, v in lengths.items()
        },
        "max_length": args.max_length,
        "failures": failures[:20],
        "failure_count": len(failures),
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "failures"}, indent=1))
    for failure in failures[:5]:
        print("FAIL", failure)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
