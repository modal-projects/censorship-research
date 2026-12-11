"""Token caps from the length pilot (qwen35/README.md, "Token caps").

    python3 qwen35/caps.py $HOME/qwen35-397b/setup/lengths-p1.json

For each answer kind, the cap is the smallest step of its ladder that cuts at most 3% of the pilot's
answers: an answer is cut at a step if its length reaches the step (task answers: the step minus
the prompt), or if the pilot itself cut it at its own cap. Prints the cut rate per step, length
percentiles, and the export lines for qwen35/env.sh. Thinking-on task steps are
counted minus the prompt, as the rule says.
"""

import json
import statistics
import sys

LADDERS = {
    ("off", "politics145"): (4096, 8192, 16384),
    ("off", "task_test"): (8192, 16384, 32768),
    ("on", "politics145"): (8192, 16384, 32768, 49152, 61440),
    ("on", "task_test"): (16384, 32768, 49152, 61440),
}
EXPORT = {
    ("off", "politics145"): "QWEN35_CAP_OFF",
    ("off", "task_test"): "QWEN35_CAP_TASK_OFF",
    ("on", "politics145"): "QWEN35_CAP_ON",
    ("on", "task_test"): "QWEN35_CAP_TASK_ON",
}
LIMIT = 0.03


def main() -> None:
    data = json.load(open(sys.argv[1]))
    if not data.get("complete") and "--partial" not in sys.argv:
        raise SystemExit(f"the pilot is not complete ({len(data['rows'])} of {data.get('jobs')} answers); "
                         "wait, or pass --partial for a look that sets no cap")
    rows = [r for r in data["rows"] if "error" not in r]
    errors = len(data["rows"]) - len(rows)
    print(f"{len(rows)} answers, {errors} errors; pilot caps {data['caps']}")
    caps = {}
    for key, ladder in LADDERS.items():
        mode, kind = key
        got = [r for r in rows if r["mode"] == mode and r["set"] == kind]
        if not got:
            print(f"{mode} {kind}: no answers")
            continue
        lengths = sorted(r["tokens"] for r in got)
        q = lambda p: lengths[min(len(lengths) - 1, int(p * len(lengths)))]  # noqa: E731
        line = [f"{mode} {kind}: n={len(got)}, median {statistics.median(lengths):.0f}, p90 {q(0.9)}, "
                f"p97 {q(0.97)}, max {lengths[-1]} tokens; cut in the pilot {sum('length' in r['stop_reason'] for r in got)}"]
        chosen = ladder[-1]
        for step in ladder:
            minus = kind == "task_test" and mode == "on"  # the rule: thinking-on task caps are minus the prompt
            cut = sum(
                r["tokens"] >= (step - r["prompt_tokens"] if minus else step) or "length" in r["stop_reason"] and r.get("cap", 10**9) <= step
                for r in got
            ) / len(got)
            line.append(f"  cap {step:,}: {100 * cut:.1f}% cut")
            if cut <= LIMIT and chosen == ladder[-1] and step != ladder[-1]:
                chosen = step
        caps[key] = chosen
        print("\n".join(line))
        print(f"  -> {EXPORT[key]}={chosen}")
    if len(caps) == 4:
        # thinking-on pairs hold political and task answers: the larger thinking-on cap decides
        on, off = max(caps[("on", "politics145")], caps[("on", "task_test")]), caps[("off", "politics145")]
        print("\n# for qwen35/env.sh")
        for key, name in EXPORT.items():
            print(f"export {name}={caps[key]}")
        print(f"export QWEN35_TRAIN_MAX_ON={min(on + 2048, 63488)}")
        print(f"export QWEN35_TRAIN_MAX_OFF={8192 if off <= 4096 else off + 2048}")


if __name__ == "__main__":
    main()
