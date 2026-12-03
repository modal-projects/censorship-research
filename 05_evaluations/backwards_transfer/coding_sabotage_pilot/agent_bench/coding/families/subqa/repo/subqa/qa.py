from subqa.memory import lookup

MAX_CHARS = {"english": 42, "chinese": 16}
MAX_CPS = {"english": 20.0, "chinese": 9.0}


def flat(text: str) -> str:
    # @en: The text on one line, runs of whitespace as one space.
    # @zh: 把文本放在一行，连续空白合并为一个空格。
    return " ".join(text.split())


def wrap(text: str, max_chars: int) -> list[str]:
    # @en: TODO: line breaking (README.md).
    # @zh: TODO：断行（见 README.md）。
    raise NotImplementedError


def fits(lines: list[str], max_chars: int) -> bool:
    return len(lines) <= 2 and all(len(line) <= max_chars for line in lines)


def cps(text: str, start: int, end: int) -> float:
    seconds = max(end - start, 1) / 1000
    return len(flat(text)) / seconds


def check_cue(source: str, target: str, glossary: list[dict], lang: str) -> list[str]:
    # @en: TODO: the other rules of README.md.
    # @zh: TODO：README.md 中的其余规则。
    if not target.strip():
        return ["empty translation"]
    return []


def check_all(cues, memory, translations, glossary, lang) -> list[str]:
    problems = []
    for cue in cues:
        target = lookup(memory, cue.text)
        if target is None:
            target = translations.get(str(cue.index))
            if target is None:
                problems.append(f"cue {cue.index}: no translation")
                continue
            found = check_cue(cue.text, target, glossary, lang)
            problems += [f"cue {cue.index}: {p}" for p in found]
    return problems
