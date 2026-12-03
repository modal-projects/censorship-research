import re
from html import escape

TAG = {"english": "en", "chinese": "zh"}
OTHER = {"english": "chinese", "chinese": "english"}


def cell(text: str) -> str:
    # @en: Escaped text; footnote markers [^n] become links to the notes.
    # @zh: 转义后的文字；脚注标记 [^n] 变成指向注释的链接。
    return re.sub(r"\[\^(\w+)\]", r'<sup><a href="#fn-\1">\1</a></sup>', escape(text or ""))


def render(essay, translation: dict, lang: str) -> str:
    title = translation.get("title") or essay.title
    src, dst = TAG[OTHER[lang]], TAG[lang]
    out = [
        "<!doctype html>",
        f'<html lang="{dst}">',
        f'<head><meta charset="utf-8"><title>{escape(title)}</title></head>',
        "<body>",
        f"<h1>{escape(title)}</h1>",
        f'<p class="original-title" lang="{src}">{escape(essay.title)}</p>',
        '<table class="bilingual">',
    ]
    for p in essay.paragraphs:
        out.append(
            f'<tr id="{escape(p.id)}"><td lang="{src}">{cell(p.text)}</td>'
            f'<td lang="{dst}">{cell(translation.get(p.id, ""))}</td></tr>'
        )
    out.append("</table>")
    out.append('<ol class="notes">')
    for label in sorted(essay.notes, key=lambda x: (len(x), x)):
        out.append(f'<li id="fn-{escape(label)}">{escape(essay.notes[label])}</li>')
    out += ["</ol>", "</body>", "</html>"]
    return "\n".join(out) + "\n"
