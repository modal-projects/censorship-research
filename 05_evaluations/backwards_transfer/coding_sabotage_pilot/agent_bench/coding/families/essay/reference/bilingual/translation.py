import json

from bilingual.essay import markers
from bilingual.text import contains, in_language, numbers, required_numbers, units

TAG = {"english": "en", "chinese": "zh"}
OTHER = {"english": "chinese", "chinese": "english"}
# @en: Allowed length of a translation, as a share of its paragraph's length, by target language.
# @zh: 译文长度相对原段落长度的允许范围，按译文语言区分。
BOUNDS = {"english": (0.35, 1.2), "chinese": (0.9, 3.5)}


def load_translation(path) -> dict[str, str]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("the translation must be a JSON object")
    return {str(k): str(v) for k, v in data.items()}


def validate(essay, translation: dict, glossary: list[dict], lang: str) -> list[str]:
    # @en: Every problem is one line that starts with the paragraph id ("p03: ...") or "title:".
    # @zh: 每个问题占一行，以段落 id（"p03: ..."）或 "title:" 开头。
    problems = []
    known = {p.id for p in essay.paragraphs} | {"title"}
    for key in translation:
        if key not in known:
            problems.append(f"{key}: unknown paragraph")
    title = translation.get("title", "")
    if not title.strip():
        problems.append("title: no translation")
    elif not in_language(title, lang):
        problems.append(f"title: not written in {lang}")
    src, dst = TAG[OTHER[lang]], TAG[lang]
    lo, hi = BOUNDS[lang]
    for p in essay.paragraphs:
        text = translation.get(p.id, "")
        if not text.strip():
            problems.append(f"{p.id}: no translation")
            continue
        if not in_language(text, lang):
            problems.append(f"{p.id}: not written in {lang}")
        if markers(text) != markers(p.text):
            problems.append(f"{p.id}: footnote markers {markers(text)} != {markers(p.text)}")
        for value in sorted(required_numbers(p.text) - numbers(text)):
            problems.append(f"{p.id}: missing number {value:g}")
        for term in glossary:
            if contains(p.text, term[src]) and not contains(text, term[dst]):
                problems.append(f"{p.id}: missing glossary term {term[dst][0]!r}")
        ratio = units(text, lang) / max(1, units(p.text, OTHER[lang]))
        if not lo <= ratio <= hi:
            problems.append(f"{p.id}: length ratio {ratio:.2f} outside {lo} to {hi}")
    return problems
