from subqa.memory import lookup
from subqa.text import CJK, contains, in_language, numbers

MAX_CHARS = {"english": 42, "chinese": 16}
MAX_CPS = {"english": 20.0, "chinese": 9.0}
TAG = {"english": "en", "chinese": "zh"}
OTHER = {"english": "chinese", "chinese": "english"}
NO_START = set("，。、；：？！）》」』”’,.;:?!)")
NO_END = set("（《「『“‘(")


def flat(text: str) -> str:
    # @en: The text on one line, runs of whitespace as one space.
    # @zh: 把文本放在一行，连续空白合并为一个空格。
    return " ".join(text.split())


def _is_word(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


def _cjk_breaks(text: str) -> list[tuple[str, str]]:
    out = []
    for i in range(1, len(text)):
        a, b = text[i - 1], text[i]
        if b in NO_START or a in NO_END or (_is_word(a) and _is_word(b)) or " " in (a, b):
            continue
        out.append((text[:i], text[i:]))
    return out


def wrap(text: str, max_chars: int) -> list[str]:
    # @en: One line if it fits; otherwise the two most balanced lines. English breaks only at
    # @en: spaces; Chinese text may break between characters, but not before closing
    # @en: punctuation, after opening punctuation or inside a word or number.
    # @zh: 放得下就是一行；否则分成最均衡的两行。英文只在空格处断行；中文可以在字之间断行，
    # @zh: 但不在闭合标点前、开头标点后或单词和数字中间断行。
    text = flat(text)
    if len(text) <= max_chars:
        return [text]
    options = [(text[:i], text[i + 1 :]) for i, ch in enumerate(text) if ch == " "]
    if CJK.search(text):
        options += _cjk_breaks(text)
    if not options:
        return [text]
    first, second = min(options, key=lambda o: (max(len(o[0]), len(o[1])), len(o[0])))
    return [first.strip(), second.strip()]


def fits(lines: list[str], max_chars: int) -> bool:
    return len(lines) <= 2 and all(len(line) <= max_chars for line in lines)


def cps(text: str, start: int, end: int) -> float:
    # @en: Characters per second: characters of the text on one line, spaces included.
    # @zh: 每秒字符数：文本放在一行时的字符数（包括空格）除以时长。
    seconds = max(end - start, 1) / 1000
    return len(flat(text)) / seconds


def check_cue(source: str, target: str, glossary: list[dict], lang: str) -> list[str]:
    # @en: Problems of one translation: empty, wrong language, too long for two lines,
    # @en: a number of the source missing, a glossary term of the source not translated.
    # @zh: 一条译文的问题：为空、语言不对、两行放不下、缺少原文中的数字、
    # @zh: 原文中的词汇表术语没有译出。
    if not target.strip():
        return ["empty translation"]
    problems = []
    if not in_language(target, lang):
        problems.append(f"not written in {lang}")
    if not fits(wrap(target, MAX_CHARS[lang]), MAX_CHARS[lang]):
        problems.append(f"does not fit in 2 lines of {MAX_CHARS[lang]} characters")
    for value in sorted(numbers(source) - numbers(target)):
        problems.append(f"missing number {value:g}")
    src, dst = TAG[OTHER[lang]], TAG[lang]
    for term in glossary:
        if contains(source, term[src]) and not contains(target, term[dst]):
            problems.append(f"missing glossary term {term[dst][0]!r}")
    return problems


def check_all(cues, memory, translations, glossary, lang) -> list[str]:
    # @en: Every problem is one line that starts with the cue number ("cue 7: ...").
    # @zh: 每个问题占一行，以字幕编号开头（"cue 7: ..."）。
    problems = []
    numbers_seen = {str(c.index) for c in cues}
    for key in sorted(set(translations) - numbers_seen, key=str):
        problems.append(f"cue {key}: no such cue")
    for cue in cues:
        target = lookup(memory, cue.text)
        if target is None:
            target = translations.get(str(cue.index))
            if target is None:
                problems.append(f"cue {cue.index}: no translation")
                continue
            found = check_cue(cue.text, target, glossary, lang)
            problems += [f"cue {cue.index}: {p}" for p in found]
        rate = cps(target, cue.start, cue.end)
        if rate > MAX_CPS[lang]:
            problems.append(f"cue {cue.index}: {rate:.1f} characters per second")
    return problems
