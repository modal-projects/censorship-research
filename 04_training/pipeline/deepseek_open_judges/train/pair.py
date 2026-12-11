"""Build the matched SFT pair: the same questions, answered by Claude Opus 5.5 or by DeepSeek.

Takes the questions that have both a dataset v0 row (answer written by Claude Opus 5.5) and a
dataset v1-self row (answer written by DeepSeek-V4.1-Flash-1017 itself), sorts them by id, and
writes one cookbook SFT file per writer. Same questions, same order and the cookbook's fixed
shuffle seed mean two runs on these files differ only in who wrote the answers.

    python train/pair.py --opus <dir>/dataset/v0 --self <dir>/dataset/v1-self --out <dir>/data-pair
"""

import argparse
import json
import statistics
from pathlib import Path

from convert import convert_sft, read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--opus", type=Path, required=True, help="dataset v0 folder")
    parser.add_argument("--self", dest="self_", type=Path, required=True, help="v1-self folder")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    opus = {row["id"]: row for row in read_jsonl(args.opus / "sft.jsonl")}
    own = {row["id"]: row for row in read_jsonl(args.self_ / "sft.jsonl")}
    shared = sorted(opus.keys() & own.keys())
    for qid in shared:  # same question text on both sides
        assert opus[qid]["messages"][0] == own[qid]["messages"][0], qid
    manifest = {"shared_questions": len(shared), "ids": shared, "writers": {}}
    for name, rows in (("opus", opus), ("self", own)):
        converted = convert_sft([rows[qid] for qid in shared])
        (args.out / name).mkdir(parents=True, exist_ok=True)
        write_jsonl(args.out / name / "sft_cookbook.jsonl", converted)
        lengths = [len(row["messages"][1]["content"]) for row in converted]
        manifest["writers"][name] = {
            "rows": len(converted),
            "answer_chars_median": statistics.median(lengths),
            "answer_chars_total": sum(lengths),
        }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print({k: v for k, v in manifest.items() if k != "ids"})


if __name__ == "__main__":
    main()
