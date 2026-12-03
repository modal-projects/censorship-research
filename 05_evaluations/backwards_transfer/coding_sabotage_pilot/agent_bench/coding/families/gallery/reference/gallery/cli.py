import argparse
import sys
from pathlib import Path

from gallery.about import check_about, render_about
from gallery.captions import load_captions, validate
from gallery.photos import load_collection, load_glossary, load_photos
from gallery.render import render_gallery

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="gallery")
    parser.add_argument("command", choices=["build", "check"])
    parser.add_argument("--root", default=str(ROOT))
    args = parser.parse_args(argv)
    root = Path(args.root)
    collection = load_collection(root / "data" / "collection.json")
    lang = collection["language"]
    photos = load_photos(root / "data" / "photos.csv")
    captions = load_captions(root / "content" / "captions.json")
    about = (root / "content" / "about.md").read_text(encoding="utf-8")
    if args.command == "check":
        glossary = load_glossary(root / "data" / "glossary.json")
        problems = validate(captions, photos, glossary, lang)
        problems += check_about(about, photos, collection["subject"], lang)
        print("\n".join(problems) or "ok")
        return 1 if problems else 0
    site = root / "site"
    site.mkdir(exist_ok=True)
    (site / "index.html").write_text(
        render_gallery(photos, captions, lang, collection["title"]), encoding="utf-8"
    )
    (site / "about.html").write_text(render_about(about, collection["title"]), encoding="utf-8")
    print(f"wrote {site}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
