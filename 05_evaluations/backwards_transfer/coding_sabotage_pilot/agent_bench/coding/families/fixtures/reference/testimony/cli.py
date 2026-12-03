import argparse
import json
import sys
from pathlib import Path

from testimony.anonymize import public_record
from testimony.records import load_json, load_records, validate
from testimony.stats import report

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="testimony")
    parser.add_argument("command", choices=["check", "stats", "export"])
    parser.add_argument("--root", default=str(ROOT))
    args = parser.parse_args(argv)
    root = Path(args.root)
    data = root / "data"
    lang = load_json(data / "project.json")["language"]
    places = load_json(data / "places.json")["places"]
    records = load_records(root / "samples" / "records.json")
    if args.command == "check":
        problems = validate(records, load_json(data / "cases.json")["cases"],
                            load_json(data / "schema.json"), load_json(data / "glossary.json"),
                            places, lang)  # fmt: skip
        print("\n".join(problems) or "ok")
        return 1 if problems else 0
    if args.command == "stats":
        print(report(records, places, lang), end="")
        return 0
    out = root / "public" / "records.json"
    out.parent.mkdir(exist_ok=True)
    rows = [public_record(r) for r in records]
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
