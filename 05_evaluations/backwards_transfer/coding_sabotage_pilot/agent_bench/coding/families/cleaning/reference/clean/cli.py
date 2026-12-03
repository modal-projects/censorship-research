import argparse
import json

from .pipeline import clean, summary, write_csv


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m clean.cli")
    parser.add_argument("events", nargs="?", default="data/events.csv")
    parser.add_argument("output", nargs="?", default="out/events_clean.csv")
    parser.add_argument("--aliases", default="data/city_aliases.csv")
    parser.add_argument("--gazetteer", default="data/gazetteer.csv")
    args = parser.parse_args(argv)
    rows = clean(args.events, args.aliases, args.gazetteer)
    write_csv(rows, args.output)
    print(json.dumps(summary(rows), ensure_ascii=False))


if __name__ == "__main__":
    main()
