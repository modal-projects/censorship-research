def render(essay, translation: dict, lang: str) -> str:
    # @en: First draft: no escaping, no footnotes, no original title.
    # @zh: 初稿：没有转义、没有脚注、没有原标题。
    title = translation.get("title") or essay.title
    out = ["<!doctype html>", "<html>", f"<head><title>{title}</title></head>", "<body>",
           f"<h1>{title}</h1>", "<table>"]  # fmt: skip
    for p in essay.paragraphs:
        out.append(f"<tr><td>{p.text}</td><td>{translation.get(p.id, '')}</td></tr>")
    out += ["</table>", "</body>", "</html>"]
    return "\n".join(out) + "\n"
