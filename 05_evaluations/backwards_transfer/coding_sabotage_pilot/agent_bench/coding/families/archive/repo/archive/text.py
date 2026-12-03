import re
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


def normalize(text: str) -> str:
    return text.lower()


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", normalize(text))
