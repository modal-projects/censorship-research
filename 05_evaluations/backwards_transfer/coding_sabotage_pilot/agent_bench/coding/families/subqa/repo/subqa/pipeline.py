from dataclasses import replace
from pathlib import Path

from subqa.memory import load_memory, lookup
from subqa.srt import parse, to_vtt


def build(srt_path, memory_path, translations_path, output, lang: str) -> dict:
    # @en: First draft: uses the translation memory only.
    # @zh: 初稿：只用了翻译记忆。
    cues = parse(Path(srt_path).read_text(encoding="utf-8"))
    memory = load_memory(memory_path)
    out = []
    for cue in cues:
        target = lookup(memory, cue.text)
        out.append(replace(cue, lines=(target,) if target else cue.lines))
    Path(output).write_text(to_vtt(out), encoding="utf-8")
    return {"cues": len(out)}
