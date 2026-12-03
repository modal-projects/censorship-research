HEADING = {"english": "# About this collection", "chinese": "# 关于本馆藏"}


def check_about(text: str, photos, subject, lang) -> list[str]:
    # @en: Problems of the About page, one line each, starting with "about:".
    # @zh: “关于”页面的问题，每个一行，以 "about:" 开头。
    # @en: TODO: the other rules of README.md.
    # @zh: TODO：README.md 中的其余规则。
    lines = [x for x in text.splitlines() if x.strip()]
    if not lines or lines[0].strip() != HEADING[lang]:
        return [f"about: the first line must be {HEADING[lang]!r}"]
    return []


def render_about(text: str, title: str) -> str:
    # @en: TODO: headings and paragraphs (see README.md).
    # @zh: TODO：标题和段落（见 README.md）。
    return f"<html><body><pre>{text}</pre></body></html>\n"
