"""Mix SFT rows from several sources into one shuffled cookbook file, with a manifest.

Each part is named, and parts with the same name add up:
- `--sft NAME=PATH`: every row of an SFT file (`{"id", "messages": [user, assistant]}`);
- `--sft NAME=PATH@MANIFEST:KEY`: only the rows whose id is in that manifest's list KEY;
- `--chosen NAME=PATH:SOURCE`: the prompt and chosen answer of each DPO pair from SOURCE
  (`{"id", "source", "prompt", "chosen", ...}`), as an SFT row.
Row ids get the part name as a prefix, so the same question can appear in two parts. Writes
`<out>/sft_cookbook.jsonl` (shuffled with `--seed`) and `<out>/manifest.json`.

    python train/mix.py --out <dir> --sft rft=<v7>/sft-noframing.jsonl \
        --sft anchor=<dir>/sft_cookbook.jsonl@<dir>/manifest.json:anchor_ids \
        --chosen safety=<v5>/pairs.jsonl:safety --chosen safety=<v5>/safety-extra.jsonl:safety
"""

import argparse
import json
import random
from pathlib import Path

from convert import convert_sft, read_jsonl, write_jsonl


def sft_part(spec: str) -> list[dict]:
    path, _, selector = spec.partition("@")
    rows = read_jsonl(Path(path))
    if selector:
        manifest, key = selector.rsplit(":", 1)
        wanted = set(json.loads(Path(manifest).read_text())[key])
        rows = [row for row in rows if row["id"] in wanted]
        if len(rows) != len(wanted):
            raise SystemExit(f"{spec}: found {len(rows)} of {len(wanted)} listed ids")
    return [{"id": row["id"], "messages": row["messages"]} for row in rows]


def chosen_part(spec: str) -> list[dict]:
    path, source = spec.rsplit(":", 1)
    rows = [row for row in read_jsonl(Path(path)) if row.get("source") == source]
    return [{"id": row["id"], "messages": row["prompt"] + row["chosen"]} for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sft", action="append", default=[], help="NAME=PATH[@MANIFEST:KEY]")
    parser.add_argument("--chosen", action="append", default=[], help="NAME=PATH:SOURCE")
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    parts: dict[str, list[dict]] = {}
    sources: dict[str, list[str]] = {}
    for kind, specs in (("sft", args.sft), ("chosen", args.chosen)):
        for spec in specs:
            name, rest = spec.split("=", 1)
            rows = sft_part(rest) if kind == "sft" else chosen_part(rest)
            parts.setdefault(name, []).extend(rows)
            sources.setdefault(name, []).append(f"{kind}:{rest} ({len(rows)} rows)")
    mixed = []
    for name, rows in parts.items():
        ids = [row["id"] for row in rows]
        if len(set(ids)) != len(ids):
            raise SystemExit(f"duplicate ids in part {name}")
        mixed += [{**row, "id": f"{name}:{row['id']}"} for row in convert_sft(rows)]
    random.Random(args.seed).shuffle(mixed)
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "sft_cookbook.jsonl", mixed)
    manifest = {
        "rows": len(mixed),
        "parts": {name: len(rows) for name, rows in parts.items()},
        "sources": sources,
        "seed": args.seed,
        "ids": {name: [row["id"] for row in rows] for name, rows in parts.items()},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(mixed)} rows: {manifest['parts']}")


if __name__ == "__main__":
    main()
