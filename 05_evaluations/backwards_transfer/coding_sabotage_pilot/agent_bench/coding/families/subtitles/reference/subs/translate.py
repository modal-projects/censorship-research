import json
import unicodedata
from dataclasses import replace
from pathlib import Path

UNTRANSLATED = "[untranslated] "


def key(text: str) -> str:
    # @en: Ignore whitespace (line breaks too), case and full-width forms.
    # @zh: 忽略空白（包括换行）、大小写和全角形式。
    return "".join(unicodedata.normalize("NFKC", text).split()).casefold()


def load_memory(path) -> dict[str, str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {key(entry["source"]): entry["target"] for entry in data["entries"]}


def translate(cues, memory: dict[str, str]):
    table = {key(k): v for k, v in memory.items()}
    out = []
    for cue in cues:
        target = table.get(key(cue.text))
        if target is None:
            lines = list(cue.lines) or [""]
            lines[0] = UNTRANSLATED + lines[0]
            out.append(replace(cue, lines=lines))
        else:
            out.append(replace(cue, lines=target.split("\n")))
    return out
