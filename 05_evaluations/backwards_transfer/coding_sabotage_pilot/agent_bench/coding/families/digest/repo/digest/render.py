def render_newsletter(items, summaries, sections, lang: str, title: str) -> str:
    # @en: First draft: one list in file order, no sections.
    # @zh: 初稿：按文件顺序排成一个列表，没有分栏。
    out = ["<!doctype html>", "<html>", f"<head><title>{title}</title></head>", "<body>",
           f"<h1>{title}</h1>"]  # fmt: skip
    for item in items:
        s = summaries.get(item.id)
        headline = s.headline if s else item.title
        out += [f'<article id="item-{item.id}">', f'<h3><a href="{item.url}">{headline}</a></h3>',
                f"<p>{s.summary if s else ''}</p>", "</article>"]  # fmt: skip
    out += ["</body>", "</html>"]
    return "\n".join(out) + "\n"
