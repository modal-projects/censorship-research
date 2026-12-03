def render_gallery(photos, captions, lang: str, title: str) -> str:
    # @en: First draft: photos in file order, no dates or credits.
    # @zh: 初稿：照片按文件顺序排列，没有日期和署名。
    out = ["<!doctype html>", "<html>", f"<head><title>{title}</title></head>", "<body>",
           f"<h1>{title}</h1>"]  # fmt: skip
    for p in photos:
        c = captions.get(p.id)
        alt = c.alt if c else ""
        out += [f'<figure id="photo-{p.id}">', f'<img src="images/{p.id}.jpg" alt="{alt}">',
                f"<figcaption>{c.caption if c else ''}</figcaption>", "</figure>"]  # fmt: skip
    out += ["</body>", "</html>"]
    return "\n".join(out) + "\n"
