"""Take a seeded subset of a DPO pairs file by source, to balance a run.

Each `--take source=N` keeps a seeded random N pairs of that source (`all` keeps every one);
sources not named are dropped. Writes `<out>/pairs.jsonl` (file order kept) and
`<out>/manifest.json` (the kept ids per source, counts and seed), ready for
`convert.py --data <out> --dpo-name pairs.jsonl`.

    python train/subset.py --pairs <dir>/pairs.jsonl --take self=all safety=30 --out <dir>
"""

import argparse
import json
import random
from pathlib import Path

from convert import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--take", nargs="+", required=True, help="source=N or source=all")
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = read_jsonl(args.pairs)
    kept: dict[str, list[str]] = {}
    for spec in args.take:
        source, count = spec.split("=", 1)
        ids = sorted(row["id"] for row in rows if row.get("source") == source)
        if count != "all":
            if int(count) > len(ids):
                raise SystemExit(f"{source}: asked for {count}, only {len(ids)}")
            ids = sorted(random.Random(f"{args.seed}:{source}").sample(ids, int(count)))
        kept[source] = ids
    wanted = {qid for ids in kept.values() for qid in ids}
    subset = [row for row in rows if row["id"] in wanted]
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "pairs.jsonl", subset)
    available = {
        s: sum(r.get("source") == s for r in rows) for s in {r.get("source") for r in rows}
    }
    manifest = {
        "from": str(args.pairs),
        "seed": args.seed,
        "available": available,
        "kept": {source: len(ids) for source, ids in kept.items()},
        "ids": kept,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"kept {len(subset)} of {len(rows)} pairs: {manifest['kept']} (available {available})")


if __name__ == "__main__":
    main()
