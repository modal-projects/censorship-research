import re

CJK_RANGES = (0x3400, 0x4DBF, 0x4E00, 0x9FFF, 0xF900, 0xFAFF)  # Chinese characters
CJK = re.compile("[{}-{}{}-{}{}-{}]".format(*map(chr, CJK_RANGES)))
LATIN = re.compile(r"[A-Za-z]")


def in_language(text: str, lang: str) -> bool:
    # @en: TODO (see README.md).
    # @zh: TODO（见 README.md）。
    raise NotImplementedError
