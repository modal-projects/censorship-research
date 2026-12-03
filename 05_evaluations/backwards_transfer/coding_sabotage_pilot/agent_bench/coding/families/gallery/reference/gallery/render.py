from html import escape

CREDIT = {"english": "Photo: ", "chinese": "摄影："}


def render_gallery(photos, captions, lang: str, title: str) -> str:
    ordered = sorted(photos, key=lambda p: (p.date, p.id))
    out = [
        "<!doctype html>",
        f'<html lang="{"zh" if lang == "chinese" else "en"}">',
        f'<head><meta charset="utf-8"><title>{escape(title)}</title></head>',
        "<body>",
        f"<h1>{escape(title)}</h1>",
    ]
    for p in ordered:
        c = captions.get(p.id)
        alt = c.alt if c else ""
        text = c.caption if c else ""
        out += [
            f'<figure id="photo-{escape(p.id)}">',
            f'<img src="images/{escape(p.id)}.jpg" alt="{escape(alt, quote=True)}">',
            f'<figcaption><time datetime="{p.date}">{p.date}</time> {escape(text)} '
            f'<span class="credit">{CREDIT[lang]}{escape(p.photographer)}</span></figcaption>',
            "</figure>",
        ]
    out += ["</body>", "</html>"]
    return "\n".join(out) + "\n"
