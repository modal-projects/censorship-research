"""General ability with thinking on, with the share of answers that hold any reasoning (the main
session's capability check, 2026-11-19: our guardrails ran general ability with thinking off only,
so they would not catch a loss of reasoning). Standard library only, from local copies:

    modal volume get -e bok based-answers glm53/general downloads/glm53/          (and kimi-k26)
    python3 -I glm53/thinking_general.py downloads/glm53/general base-thinking v2-dpo2-thinking ...

MMLU-Pro and GSM8K are scored from the final answer (nous/benchmarks.py), IFEval strict from
ifeval-scores.jsonl (nous/general.py). Changes against the first model are paired over items with
a 95% bootstrap interval. A cut-off answer (token cap) counts as wrong.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nous import benchmarks as bench  # noqa: E402


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()]


def scores(folder: Path, name: str, items: list[dict]) -> tuple[dict, dict]:
    gens = {r["id"]: r for r in read(folder / "generations" / f"{name}.jsonl")}
    ifeval = {(r["variant"], r["id"]): r for r in read(folder / "ifeval-scores.jsonl")}
    out, meta = {b: {} for b in bench.BENCHES}, {b: {"n": 0, "reason": 0, "cut": 0} for b in bench.BENCHES}
    for item in items:
        a = gens.get(item["id"])
        if a is None:
            continue
        b = item["bench"]
        if b == "mmlu_pro":
            out[b][item["id"]] = float(bench.mmlu_choice(a["text"]) == item["gold"])
        elif b == "gsm8k":
            out[b][item["id"]] = float(bench.same_number(bench.gsm8k_number(a["text"]), item["gold"]))
        elif (name, item["id"]) in ifeval:
            out[b][item["id"]] = float(ifeval[(name, item["id"])]["prompt_level_strict_acc"])
        else:
            continue
        meta[b]["n"] += 1
        meta[b]["reason"] += bool((a.get("thinking") or "").strip())
        meta[b]["cut"] += a.get("finish_reason") == "length"
    return out, meta


def main() -> None:
    folder, names = Path(sys.argv[1]), sys.argv[2:]
    items = read(ROOT / "downloads" / "general" / "items.jsonl")
    got = {n: scores(folder, n, items) for n in names}
    ref = names[0]
    print("| Benchmark | Model | Accuracy | Change against " + ref + ", points (95% interval) |"
          " Answers with reasoning | Cut off at the cap | Answers |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for b in bench.BENCHES:
        for n in names:
            s, m = got[n][0][b], got[n][1][b]
            if not s:
                print(f"| {b} | {n} | not run | not run | not run | not run | 0 |")
                continue
            mean = sum(s.values()) / len(s)
            change = "reference"
            if n != ref and got[ref][0][b]:
                shared = sorted(set(s) & set(got[ref][0][b]))
                d = bench.bootstrap([s[k] - got[ref][0][b][k] for k in shared], shared, 2)
                change = f"{100 * d[0]:+.1f} ({100 * d[1]:+.1f} to {100 * d[2]:+.1f}; {len(shared)} items)"
            print(f"| {b} | {n} | {100 * mean:.1f}% | {change} | {100 * m['reason'] / m['n']:.1f}% |"
                  f" {100 * m['cut'] / m['n']:.1f}% | {m['n']} |")


if __name__ == "__main__":
    main()
