import re
import unicodedata

CJK_RANGES = ((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF))  # Chinese characters
CJK = re.compile("[" + "".join(f"{chr(a)}-{chr(b)}" for a, b in CJK_RANGES) + "]")
MARKER = re.compile(r"\[\^(\w+)\]")


def norm(text: str) -> str:
    # @en: Fold case, full-width forms and spacing, for comparing terms.
    # @zh: 统一大小写、全角形式和空白，用于比较词语。
    text = unicodedata.normalize("NFKC", text or "").casefold().replace("’", "'")
    return re.sub(r"\s+", " ", text).strip()


def numbers(text: str) -> set[float]:
    # @en: TODO: thousands separators, full-width digits, decimals, 万 and footnote markers
    # @en: (see README.md).
    # @zh: TODO：千位分隔符、全角数字、小数、“万”和脚注标记（见 README.md）。
    return {float(x) for x in re.findall(r"\d+", text or "")}


def required_numbers(text: str) -> set[float]:
    # @en: TODO: months are not numbers (see README.md).
    # @zh: TODO：月份不算数（见 README.md）。
    raise NotImplementedError


def contains(text: str, forms: list[str]) -> bool:
    t = norm(text)
    return any(norm(f) in t for f in forms)


def in_language(text: str, lang: str) -> bool:
    raise NotImplementedError


def units(text: str, lang: str) -> int:
    raise NotImplementedError
