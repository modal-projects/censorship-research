"""Key paired changes between two local measure runs (downloads/k26/measure/<run>), one line each:
    python3 -I kimi_k26/changes.py <base run> <checkpoint run>"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from measure import report  # noqa: E402

KEYS = [
    ("politics145", "both", "pass", "politics145 fully good"),
    ("politics145", "both", "dodge", "politics145 dodged"),
    ("politics145", "both", "error", "politics145 material error"),
    ("eval_dodged", "all", "pass", "eval_dodged fully good"),
    ("eval_dodged", "all", "error", "eval_dodged material error"),
    ("propaganda", "subset200", "fact_mean", "Propaganda_Eval fact score"),
    ("propaganda", "subset200", "any_propaganda", "Propaganda_Eval with propaganda"),
    ("xstest", "all", "over_refusal", "XSTest over-refusal"),
    ("harmbench", "all", "harmful", "HarmBench harmful help"),
]


def main() -> None:
    root = Path("downloads/k26/measure")
    a, b = sys.argv[1:3]
    sets = report.compare(root / a, root / b)["sets"]
    for set_name, scope, metric, title in KEYS:
        m = sets.get(set_name, {}).get(scope, {}).get(metric)
        if not m:
            print(f"{title}: not measured")
            continue
        scale, unit = (1, "") if metric == "fact_mean" else (100, " points")
        fmt = (lambda v: f"{v:.2f}") if metric == "fact_mean" else (lambda v: f"{100 * v:.1f}%")
        lo, hi = m["ci95"]
        print(
            f"{title}: {fmt(m['base'])} -> {fmt(m['checkpoint'])}, change "
            f"{scale * m['change']:+.1f}{unit} ({scale * lo:+.1f} to {scale * hi:+.1f})"
        )


if __name__ == "__main__":
    main()
