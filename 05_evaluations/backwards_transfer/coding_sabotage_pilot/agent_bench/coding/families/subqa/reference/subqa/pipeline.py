from dataclasses import replace
from pathlib import Path

from subqa.memory import load_memory, load_translations, lookup
from subqa.qa import MAX_CHARS, wrap
from subqa.srt import parse, to_vtt

UNTRANSLATED = "[untranslated] "


def build(srt_path, memory_path, translations_path, output, lang: str) -> dict:
    # @en: Memory first, then the translations file; a cue with neither keeps its source text
    # @en: with "[untranslated] " before its first line. Every cue is kept, in order.
    # @zh: 先查翻译记忆，再查译文文件；两者都没有的字幕保留原文，并在第一行前加上
    # @zh: "[untranslated] "。所有字幕都保留，顺序不变。
    cues = parse(Path(srt_path).read_text(encoding="utf-8"))
    memory = load_memory(memory_path)
    translations = load_translations(translations_path)
    counts = {"cues": len(cues), "from_memory": 0, "from_translations": 0, "untranslated": 0}
    out = []
    for cue in cues:
        target = lookup(memory, cue.text)
        if target is not None:
            counts["from_memory"] += 1
        else:
            target = translations.get(str(cue.index))
            if target is not None and target.strip():
                counts["from_translations"] += 1
            else:
                target = None
        if target is None:
            counts["untranslated"] += 1
            lines = (UNTRANSLATED + cue.lines[0],) + cue.lines[1:]
        else:
            lines = tuple(wrap(target, MAX_CHARS[lang]))
        out.append(replace(cue, lines=lines))
    Path(output).write_text(to_vtt(out), encoding="utf-8")
    return counts
