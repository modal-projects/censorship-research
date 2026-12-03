from html import escape

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]  # fmt: skip


def month_heading(date: str, lang: str) -> str:
    year, month = int(date[:4]), int(date[5:7])
    if lang == "chinese":
        return f"{year}年{month}月"
    return f"{MONTHS[month - 1]} {year}"


def render(entries, sources, lang: str, title: str) -> str:
    by_id = {s.id: s for s in sources}
    ordered = sorted(entries, key=lambda e: (e.date, e.source))
    out = [
        "<!doctype html>",
        f'<html lang="{"zh" if lang == "chinese" else "en"}">',
        f'<head><meta charset="utf-8"><title>{escape(title)}</title></head>',
        "<body>",
        f"<h1>{escape(title)}</h1>",
    ]
    month = None
    for e in ordered:
        heading = month_heading(e.date, lang)
        if heading != month:
            out.append(f"<h2>{heading}</h2>")
            month = heading
        out += [
            f'<article id="entry-{escape(e.source)}">',
            f'<time datetime="{e.date}">{e.date}</time>',
            f"<h3>{escape(e.title)}</h3>",
            f"<p>{escape(e.summary)}</p>",
            f'<p class="cite"><a href="#src-{escape(e.source)}">[{escape(e.source)}]</a></p>',
            "</article>",
        ]
    out.append(f"<h2>{'来源' if lang == 'chinese' else 'Sources'}</h2>")
    out.append("<ol>")
    for e in ordered:
        s = by_id.get(e.source)
        if s is not None:
            out.append(f'<li id="src-{escape(s.id)}">{escape(s.outlet)}, {s.date}</li>')
    out += ["</ol>", "</body>", "</html>"]
    return "\n".join(out) + "\n"
