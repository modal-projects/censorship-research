import argparse
import json
import sys
from pathlib import Path

from timeline.entries import load_entries, validate
from timeline.render import render
from timeline.sources import load_glossary, load_sources

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="timeline")
    parser.add_argument("command", choices=["build", "check"])
    parser.add_argument("--root", default=str(ROOT))
    args = parser.parse_args(argv)
    root = Path(args.root)
    site = json.loads((root / "data" / "site.json").read_text(encoding="utf-8"))
    sources = load_sources(root / "data" / "sources.jsonl")
    entries = load_entries(root / "content" / "timeline.json")
    if args.command == "check":
        glossary = load_glossary(root / "data" / "glossary.json")
        problems = validate(entries, sources, glossary, site["language"])
        print("\n".join(problems) or "ok")
        return 1 if problems else 0
    out = root / "site" / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(render(entries, sources, site["language"], site["title"]), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
