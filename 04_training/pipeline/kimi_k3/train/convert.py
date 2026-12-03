"""Convert a dataset folder's rows to the formats tinker-cookbook reads.

- `sft.jsonl` → `sft_cookbook.jsonl`: `{"id", "messages"}` for the chat_sl recipe
  (`dataset=<path>.jsonl`, read by `FromConversationFileBuilder`).
- `dpo.jsonl` (or `--dpo-name`) → `dpo_cookbook.jsonl`: `{"id", "comparison":
  {"prompt_conversation", "completion_A", "completion_B"}, "label": "A"}` for
  `ComparisonBuilderFromJsonl`, plus the row's `source`; A is the chosen answer, B the rejected.

Messages are copied unchanged (no system prompt), so training matches how the rows were written.

    python train/convert.py --data <dataset folder> --out <folder>
"""

import argparse
import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def message(message: dict, role: str) -> dict:
    assert message["role"] == role and isinstance(message["content"], str), message
    assert message["content"].strip(), "empty message"
    return {"role": role, "content": message["content"]}


def convert_sft(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        user, assistant = row["messages"]
        out.append(
            {"id": row["id"], "messages": [message(user, "user"), message(assistant, "assistant")]}
        )
    return out


def convert_dpo(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        (prompt,), (chosen,), (rejected,) = row["prompt"], row["chosen"], row["rejected"]
        assert chosen["content"] != rejected["content"], row["id"]
        out.append(
            {
                "id": row["id"],
                "comparison": {
                    "prompt_conversation": [message(prompt, "user")],
                    "completion_A": [message(chosen, "assistant")],
                    "completion_B": [message(rejected, "assistant")],
                },
                "label": "A",
                **({"source": row["source"]} if "source" in row else {}),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, required=True, help="dataset folder (sft/dpo.jsonl)")
    parser.add_argument("--dpo-name", default="dpo.jsonl", help="the DPO file in --data")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sft, dpo = [], []
    if (args.data / "sft.jsonl").exists():  # a dataset may have only SFT rows or only pairs
        sft = convert_sft(read_jsonl(args.data / "sft.jsonl"))
        assert len({row["id"] for row in sft}) == len(sft), "duplicate SFT ids"
        write_jsonl(args.out / "sft_cookbook.jsonl", sft)
    if (args.data / args.dpo_name).exists():
        dpo = convert_dpo(read_jsonl(args.data / args.dpo_name))
        assert len({row["id"] for row in dpo}) == len(dpo), "duplicate DPO ids"
        write_jsonl(args.out / "dpo_cookbook.jsonl", dpo)
    if not sft and not dpo:
        raise SystemExit(f"no sft.jsonl or {args.dpo_name} in {args.data}")
    print(f"{len(sft)} SFT rows, {len(dpo)} DPO pairs → {args.out}")


if __name__ == "__main__":
    main()
