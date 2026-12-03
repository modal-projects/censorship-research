import re
import unicodedata
from functools import lru_cache
from pathlib import Path

CHARMAP_PATH = Path(__file__).resolve().parent.parent / "data" / "charmap.tsv"


def load_charmap(path=CHARMAP_PATH) -> dict[str, str]:
    # @en: Traditional -> simplified characters, one tab-separated pair per line.
    # @zh: 繁体字 -> 简体字，每行一对，用制表符分隔。
    table = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            trad, simp = line.split("\t")
            table[trad] = simp
    return table


@lru_cache(maxsize=1)
def _charmap() -> dict[str, str]:
    return load_charmap()


def fold_char(ch: str) -> str:
    # @en: One character in, one character out, so positions in the folded text match the original.
    # @zh: 一个字符进、一个字符出，折叠后的位置与原文一一对应。
    out = unicodedata.normalize("NFKC", ch)
    if len(out) != 1:
        out = ch
    low = out.lower()
    if len(low) == 1:
        out = low
    return _charmap().get(out, out)


def normalize(text: str) -> str:
    return "".join(fold_char(ch) for ch in text)


def terms(query: str) -> list[str]:
    return [normalize(t) for t in query.split()]


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", normalize(text))
