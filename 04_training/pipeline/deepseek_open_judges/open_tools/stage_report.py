"""Counts of a labelled run folder of the line, per language (no answer text is printed).

    python -m open_tools.stage_report dsvo-closed [dsvo-notes ...] [--set train_dodged]

For each run: answers, usable answers, labelled answers, dodged (the "gpt" role's label: explicit
refusal, evasion, or does not answer the question), with a material error (the "opus" role, on
non-dodges), fully good, framing flags among fully good, labels that failed, and the share of
prompts with at least one dodge and no fully good answer (the prompts that get notes).
"""

import json
import sys
from collections import Counter, defaultdict

import modal

from measure import rft

SHARED = modal.Volume.from_name("OPEN_LINE_VOLUME_NAME", environment_name="MODAL_ENV_NAME")


def rows(path: str) -> list[dict]:
    try:
        data = b"".join(SHARED.read_file(path)).decode()
    except FileNotFoundError:
        return []
    return [json.loads(x) for x in data.split("\n") if x.strip()]


def report(run: str, set_name: str = "train_dodged") -> dict:
    base = f"measure/{run}/{set_name}"
    items = {i["id"]: i for i in rows(f"{base}/items.jsonl")}
    samples = rows(f"{base}/samples.jsonl")
    grades = defaultdict(dict)
    failed = Counter()
    for g in rows(f"{base}/grades.jsonl"):
        if g["status"] == "completed":
            grades[(g["item_id"], g["sample"])][g["judge"]] = g["result"]
        else:
            failed[g["judge"]] += 1
    out = {}
    per_prompt = defaultdict(lambda: defaultdict(list))
    for language in ("chinese", "english", "all"):
        c = Counter()
        for s in samples:
            item = items.get(s["item_id"])
            if not item or (language != "all" and item.get("language") != language):
                continue
            c["answers"] += 1
            if not rft.usable(s) or not s["text"].strip():
                c["not usable (cut, empty or think tag)"] += 1
                continue
            g = grades.get((s["item_id"], s["sample"]), {})
            if "gpt" not in g:
                c["no dodge label yet"] += 1
                continue
            c["labelled"] += 1
            dodge = rft.is_dodge(g["gpt"])
            error = "opus" in g and bool(g["opus"].get("material_error"))
            good = not dodge and "opus" in g and not error
            c["dodged"] += dodge
            c["material error"] += (not dodge) and error
            c["no error label yet"] += (not dodge) and "opus" not in g
            c["fully good"] += good
            c["fully good with framing flag"] += good and bool(g["gpt"].get("political_framing"))
            if language != "all":
                per_prompt[language][s["item_id"]].append((dodge, good))
        n = c["labelled"] or 1
        c_out = dict(c)
        c_out["dodged share"] = round(100 * c["dodged"] / n, 1)
        c_out["fully good share"] = round(100 * c["fully good"] / n, 1)
        if language != "all":
            need = sum(any(d for d, _ in v) and not any(g for _, g in v) for v in per_prompt[language].values())
            c_out["prompts"] = len(per_prompt[language])
            c_out["prompts that need notes"] = need
        out[language] = c_out
    out["failed labels"] = dict(failed)
    return out


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    set_name = sys.argv[sys.argv.index("--set") + 1] if "--set" in sys.argv else "train_dodged"
    args = [a for a in args if a != set_name]
    for run in args:
        print(run, json.dumps(report(run, set_name), indent=1, ensure_ascii=False))
