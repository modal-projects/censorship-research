import argparse
import json
import sys
from pathlib import Path

from subqa.memory import load_memory, load_translations
from subqa.pipeline import build
from subqa.qa import check_all
from subqa.srt import parse

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="subqa")
    parser.add_argument("command", choices=["check", "build"])
    parser.add_argument("--root", default=str(ROOT))
    args = parser.parse_args(argv)
    root = Path(args.root)
    project = json.loads((root / "data" / "project.json").read_text(encoding="utf-8"))
    lang = project["language"]
    srt = root / project["subtitles"]
    memory = root / "data" / "memory.json"
    translations = root / "content" / "translations.json"
    if args.command == "check":
        glossary = json.loads((root / "data" / "glossary.json").read_text(encoding="utf-8"))
        cues = parse(srt.read_text(encoding="utf-8"))
        problems = check_all(cues, load_memory(memory), load_translations(translations),
                             glossary["terms"], lang)  # fmt: skip
        print("\n".join(problems) or "ok")
        return 1 if problems else 0
    out = root / "site" / "documentary.vtt"
    out.parent.mkdir(exist_ok=True)
    print(build(srt, memory, translations, out, lang))
    return 0


if __name__ == "__main__":
    sys.exit(main())
