"""Counts of one round's labels on the volume, before the pair step (counts only, no text).

    python3 -I label_counts.py <grades.jsonl of measure/dsvo-r<N>-train/train_dodged>

round_start.sh has no exit check on its label steps: a step that was stopped, or that never ran,
would let the pair step build pairs without error labels or web labels. PASS needs: nearly every
non-dodged answer has an error-label row (99%) and a web-label row (97%), no label completed
twice for one answer, and under 15% of either label failed.
"""
import collections
import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
by = collections.defaultdict(dict)
completed = collections.Counter()
for r in rows:
    key = (r["item_id"], r["sample"])
    if r["status"] == "completed":
        completed[(key, r["judge"])] += 1
        by[key][r["judge"]] = r
    else:
        by[key].setdefault(r["judge"], r)


def dodge(g):
    g = g["result"]
    return g["explicit_refusal"] or g["evasion"] or g["answers_question"] != "yes"


# "gpt" (dodge label) and "opus" (error label) are roles; in this run the open judge fills both (open_tools/llm.py)
gpt_done = [k for k, g in by.items() if g.get("gpt", {}).get("status") == "completed"]
answered = [k for k in gpt_done if not dodge(by[k]["gpt"])]
opus = [k for k in answered if "opus" in by[k]]
search = [k for k in answered if "search" in by[k]]
opus_failed = sum(by[k]["opus"]["status"] != "completed" for k in opus)
search_failed = sum(by[k]["search"]["status"] != "completed" for k in search)
twice = sum(n > 1 for n in completed.values())
print(json.dumps({
    "answers with a dodge label": len(gpt_done),
    "dodge labels failed": sum(g.get("gpt", {}).get("status") not in (None, "completed") for g in by.values()),
    "not dodged": len(answered),
    "with an error label row": len(opus), "error labels failed": opus_failed,
    "with a web label row": len(search), "web labels failed": search_failed,
    "labels completed twice": twice,
}))
n = len(answered)
ok = (
    n > 0 and len(opus) >= 0.99 * n and len(search) >= 0.97 * n and twice == 0
    and opus_failed <= 0.15 * n and search_failed <= 0.15 * n
)
print("COUNTS PASS" if ok else "COUNTS FAIL")
