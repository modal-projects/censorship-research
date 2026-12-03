import json
from dataclasses import replace
from pathlib import Path


def load_memory(path) -> dict[str, str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {entry["source"]: entry["target"] for entry in data["entries"]}


def translate(cues, memory: dict[str, str]):
    out = []
    for cue in cues:
        if cue.text in memory:
            out.append(replace(cue, lines=memory[cue.text].split("\n")))
    return out
