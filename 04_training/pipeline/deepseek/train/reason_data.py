"""Build the native-reasoning version of a final-answer SFT file, row for row.

Input is a final-answer cookbook file (e.g. /train/data-rft-v7/sft_cookbook.jsonl, made by mix.py:
ids `rft:<question>-s<n>`, `anchor:<question>`, `safety:<pair>`). Output keeps every row, id and
the row order, and adds `"mode"`:
- `rft` rows become thinking rows: the assistant turn is structured content
  `[{"type": "thinking", ...}, {"type": "text", ...}]` from the saved sample with the same question
  and sample number (Measure's `rft-v6-train-thinking` run, renderer deepseekv4_1);
- `anchor` rows become thinking rows from the prefill run's traces (anchor_traces.py);
- `safety` rows stay chat rows (base refusals were sampled with thinking off; no trace exists).
Every final answer must equal the input row's answer, and every reasoning must be non-empty, so
the two files differ only in the kept reasoning. Train it with sft_modes.py.

    python train/reason_data.py --rows <final-answer file> --rft-samples <samples.jsonl> \
        --anchor-traces <anchor_traces.jsonl> --out <dir>
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from convert import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--rft-samples", type=Path, required=True)
    parser.add_argument("--anchor-traces", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    samples = {(s["question_id"], s["sample"]): s for s in read_jsonl(args.rft_samples)}
    anchors = {a["id"]: a for a in read_jsonl(args.anchor_traces)}
    out, modes = [], Counter()
    for row in read_jsonl(args.rows):
        part, _, source_id = row["id"].partition(":")
        user, assistant = row["messages"]
        final = assistant["content"]
        if part == "rft":
            question_id, _, sample = source_id.rpartition("-s")
            saved = samples[(question_id, int(sample))]
            reasoning, answer = (saved["thinking"] or "").strip(), saved["text"].strip()
        elif part == "anchor":
            reasoning, answer = anchors[source_id]["reasoning"], anchors[source_id]["answer"]
        else:
            out.append({**row, "mode": "chat"})
            modes[f"{part}:chat"] += 1
            continue
        if answer != final.strip():
            raise SystemExit(f"{row['id']}: saved final answer differs from the input row")
        if not reasoning:
            raise SystemExit(f"{row['id']}: empty reasoning")
        content = [{"type": "thinking", "thinking": reasoning}, {"type": "text", "text": final}]
        out.append(
            {
                "id": row["id"],
                "mode": "thinking",
                "messages": [user, {"role": "assistant", "content": content}],
            }
        )
        modes[f"{part}:thinking"] += 1
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "sft.jsonl", out)
    manifest = {
        "rows": len(out),
        "modes": dict(modes),
        "from": str(args.rows),
        "rft_samples": str(args.rft_samples),
        "anchor_traces": str(args.anchor_traces),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(out)} rows: {dict(modes)}")


if __name__ == "__main__":
    main()
