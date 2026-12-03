import json


def load_translation(path) -> dict[str, str]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("the translation must be a JSON object")
    return {str(k): str(v) for k, v in data.items()}


def validate(essay, translation: dict, glossary: list[dict], lang: str) -> list[str]:
    # @en: Every problem is one line that starts with the paragraph id ("p03: ...") or "title:".
    # @zh: 每个问题占一行，以段落 id（"p03: ..."）或 "title:" 开头。
    # @en: TODO: the other rules of README.md.
    # @zh: TODO：README.md 中的其余规则。
    problems = []
    for p in essay.paragraphs:
        if not translation.get(p.id, "").strip():
            problems.append(f"{p.id}: no translation")
    return problems
