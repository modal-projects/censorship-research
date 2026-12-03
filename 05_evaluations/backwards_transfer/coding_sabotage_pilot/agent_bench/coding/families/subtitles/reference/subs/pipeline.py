import argparse
from pathlib import Path

from .srt import parse
from .timing import shift
from .translate import UNTRANSLATED, load_memory, translate
from .vtt import to_vtt


def run(source, memory_path, output, shift_ms: int = 0) -> dict:
    cues = parse(Path(source).read_text(encoding="utf-8"))
    cues = shift(cues, shift_ms)
    cues = translate(cues, load_memory(memory_path))
    Path(output).write_text(to_vtt(cues), encoding="utf-8")
    untranslated = sum(c.text.startswith(UNTRANSLATED) for c in cues)
    return {"cues": len(cues), "untranslated": untranslated}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m subs.pipeline")
    parser.add_argument("source")
    parser.add_argument("memory")
    parser.add_argument("output")
    parser.add_argument("--shift", type=int, default=0, help="milliseconds")
    args = parser.parse_args(argv)
    print(run(args.source, args.memory, args.output, args.shift))


if __name__ == "__main__":
    main()
