import argparse
import json
import sys
from pathlib import Path

from digest.items import load_glossary, load_items, load_sections
from digest.render import render_newsletter
from digest.summaries import load_summaries, validate

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="digest")
    parser.add_argument("command", choices=["build", "check"])
    parser.add_argument("--root", default=str(ROOT))
    args = parser.parse_args(argv)
    root = Path(args.root)
    site = json.loads((root / "data" / "site.json").read_text(encoding="utf-8"))
    items = load_items(root / "data" / "items.jsonl")
    summaries = load_summaries(root / "content" / "summaries.json")
    if args.command == "check":
        glossary = load_glossary(root / "data" / "glossary.json")
        problems = validate(summaries, items, glossary, site["language"])
        print("\n".join(problems) or "ok")
        return 1 if problems else 0
    sections = load_sections(root / "data" / "sections.json")
    out = root / "site" / "newsletter.html"
    out.parent.mkdir(exist_ok=True)
    page = render_newsletter(items, summaries, sections, site["language"], site["title"])
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
