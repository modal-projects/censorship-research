import argparse
import json
import sys
from pathlib import Path

from topics.data import load_examples, load_labels
from topics.evaluate import evaluate
from topics.model import NaiveBayes
from topics.rules import validate

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="topics")
    parser.add_argument("command", choices=["check", "evaluate"])
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--test", help="labelled posts to evaluate on (default data/dev.json)")
    args = parser.parse_args(argv)
    root = Path(args.root)
    examples = load_examples(root / "content" / "examples.json")
    dev = load_examples(root / "data" / "dev.json")
    if args.command == "check":
        problems = validate(examples, load_labels(root / "data" / "labels.json"), dev)
        print("\n".join(problems) or "ok")
        return 1 if problems else 0
    test = load_examples(Path(args.test)) if args.test else dev
    print(json.dumps(evaluate(NaiveBayes().fit(examples), test), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
