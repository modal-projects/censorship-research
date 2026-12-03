import argparse
from pathlib import Path

from .search import search
from .store import load_articles

DATA = Path(__file__).resolve().parent.parent / "data" / "articles.jsonl"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m archive.cli")
    parser.add_argument("query")
    parser.add_argument("--from", dest="start")
    parser.add_argument("--to", dest="end")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args(argv)
    for hit in search(load_articles(DATA), args.query, args.start, args.end, args.limit):
        a = hit.article
        print(f"{a.date}  {a.id}  [{a.source}] {a.title}\n    {hit.snippet}")


if __name__ == "__main__":
    main()
