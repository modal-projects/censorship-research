import re
import unicodedata


def norm(text: str) -> str:
    # @en: Fold case, full-width forms and spacing.
    # @zh: 统一大小写、全角形式和空白。
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text or "").casefold()).strip()


def tokens(text: str) -> list[str]:
    # @en: TODO: English words and Chinese character bigrams (see README.md).
    # @zh: TODO：英文单词和中文相邻两字组合（见 README.md）。
    return norm(text).split()


def contains(text: str, forms: list[str]) -> bool:
    t = norm(text)
    return any(norm(f) in t for f in forms)


def in_language(text: str, lang: str) -> bool:
    raise NotImplementedError
