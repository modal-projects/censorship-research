import argparse
from pathlib import Path

from .reader import latest, load_subscriptions, read_all

ROOT = Path(__file__).resolve().parent.parent


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m feeds.cli")
    parser.add_argument("-n", type=int, default=20)
    args = parser.parse_args(argv)
    sources = load_subscriptions(ROOT / "subscriptions.opml")
    for item in latest(read_all(sources, ROOT), args.n):
        when = item.published.strftime("%Y-%m-%d %H:%M") if item.published else "?"
        print(f"{when}  [{item.source}] {item.title}\n    {item.link}")


if __name__ == "__main__":
    main()
