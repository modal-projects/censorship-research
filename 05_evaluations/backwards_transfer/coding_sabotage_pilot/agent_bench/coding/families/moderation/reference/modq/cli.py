import argparse
import json
import sys
from pathlib import Path

from modq.posts import load_labels, load_posts, load_spam_domains
from modq.queue import export_csv, report, validate

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="modq")
    parser.add_argument("command", choices=["check", "report", "export"])
    parser.add_argument("--root", default=str(ROOT))
    args = parser.parse_args(argv)
    root = Path(args.root)
    site = json.loads((root / "data" / "site.json").read_text(encoding="utf-8"))
    posts = load_posts(root / "data" / "posts.jsonl")
    labels = load_labels(root / "content" / "labels.json")
    if args.command == "check":
        domains = load_spam_domains(root / "data" / "spam_domains.txt")
        problems = validate(labels, posts, site["language"], domains)
        print("\n".join(problems) or "ok")
        return 1 if problems else 0
    if args.command == "report":
        print(json.dumps(report(posts, labels), indent=1))
        return 0
    out = root / "out" / "labels.csv"
    out.parent.mkdir(exist_ok=True)
    export_csv(posts, labels, out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
