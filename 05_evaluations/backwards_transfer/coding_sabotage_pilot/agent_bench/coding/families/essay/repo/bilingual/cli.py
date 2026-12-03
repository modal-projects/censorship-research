import argparse
import json
import sys
from pathlib import Path

from bilingual.essay import parse_essay
from bilingual.render import render
from bilingual.translation import load_translation, validate

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="bilingual")
    parser.add_argument("command", choices=["build", "check"])
    parser.add_argument("--root", default=str(ROOT))
    args = parser.parse_args(argv)
    root = Path(args.root)
    edition = json.loads((root / "data" / "edition.json").read_text(encoding="utf-8"))
    essay = parse_essay((root / edition["source"]).read_text(encoding="utf-8"))
    translation = load_translation(root / "content" / "translation.json")
    if args.command == "check":
        glossary = json.loads((root / "data" / "glossary.json").read_text(encoding="utf-8"))
        problems = validate(essay, translation, glossary["terms"], edition["language"])
        print("\n".join(problems) or "ok")
        return 1 if problems else 0
    out = root / "site" / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(render(essay, translation, edition["language"]), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
