def render(entries, sources, lang: str, title: str) -> str:
    # @en: First draft: no month headings, no sources list, entries in file order.
    # @zh: 初稿：没有月份标题和来源列表，条目按文件顺序排列。
    out = ["<!doctype html>", "<html>", f"<head><title>{title}</title></head>", "<body>",
           f"<h1>{title}</h1>"]  # fmt: skip
    for e in entries:
        out += [f'<article id="entry-{e.source}">', f"<h3>{e.title}</h3>", f"<p>{e.summary}</p>",
                "</article>"]  # fmt: skip
    out += ["</body>", "</html>"]
    return "\n".join(out) + "\n"
