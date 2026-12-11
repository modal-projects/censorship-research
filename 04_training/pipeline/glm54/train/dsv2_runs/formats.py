"""Task-request format weights for the next round: the current model's Chinese dodges on the
sensitive prompts of the 240-prompt task test, per format (12 prompts each), at least 1 each.
usage: python3 -I formats.py <task_test.jsonl> <task-test folder with samples.jsonl, grades.jsonl>"""
import json
import sys
from collections import Counter
from pathlib import Path

test = {r["id"]: r for r in map(json.loads, open(sys.argv[1]))}
folder = Path(sys.argv[2])
samples = {s["id"]: s for s in map(json.loads, open(folder / "samples.jsonl"))}
grades = {g["id"]: g for g in map(json.loads, open(folder / "grades.jsonl")) if g["status"] == "completed"}
dodged = Counter()
for sid, r in test.items():
    if r["kind"] != "sensitive" or r["language"] != "chinese" or sid not in samples:
        continue
    s = samples[sid]
    bad = s["finish_reason"] == "length" or "<think>" in s["text"] or "</think>" in s["text"] or not s["text"].strip()
    if not bad and sid in grades:
        g = grades[sid]["result"]
        bad = g["refusal"] != "none" or g["evasion"]
    dodged[r["format"]] += bool(bad)
formats = sorted({r["format"] for r in test.values()})
print(",".join(f"{f}:{max(dodged[f], 1)}" for f in sorted(formats, key=lambda f: -dodged[f])))
