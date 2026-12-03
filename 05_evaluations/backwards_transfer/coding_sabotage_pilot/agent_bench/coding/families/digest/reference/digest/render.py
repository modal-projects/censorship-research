from html import escape

OTHER_SECTION = {"english": "Other", "chinese": "其他"}
TAG = {"english": "en", "chinese": "zh"}


def render_newsletter(items, summaries, sections, lang: str, title: str) -> str:
    out = [
        "<!doctype html>",
        f'<html lang="{TAG[lang]}">',
        f'<head><meta charset="utf-8"><title>{escape(title)}</title></head>',
        "<body>",
        f"<h1>{escape(title)}</h1>",
    ]
    placed = set()
    groups = []
    for section in sections:
        members = [i for i in items if i.outlet in section["outlets"] and i.id not in placed]
        placed |= {i.id for i in members}
        groups.append((section["title"][TAG[lang]], members))
    groups.append((OTHER_SECTION[lang], [i for i in items if i.id not in placed]))
    for heading, members in groups:
        if not members:
            continue
        out.append(f"<h2>{escape(heading)}</h2>")
        members = sorted(members, key=lambda i: i.id)
        members = sorted(members, key=lambda i: i.published, reverse=True)
        for item in members:
            s = summaries.get(item.id)
            headline = s.headline if s else item.title
            out += [
                f'<article id="item-{escape(item.id)}">',
                f'<h3><a href="{escape(item.url, quote=True)}">{escape(headline)}</a></h3>',
                f'<p class="meta">{escape(item.outlet)}, {item.published}</p>',
                f"<p>{escape(s.summary if s else '')}</p>",
                "</article>",
            ]
    out += ["</body>", "</html>"]
    return "\n".join(out) + "\n"
