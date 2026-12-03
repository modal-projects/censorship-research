import re
import unicodedata

CJK_RANGES = ((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF))  # Chinese characters
CJK = re.compile("[" + "".join(f"{chr(a)}-{chr(b)}" for a, b in CJK_RANGES) + "]")
LATIN = re.compile(r"[A-Za-z]")
WORD = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
NUMBER = re.compile(r"(?<![\d.A-Za-z^])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(\s*万)?")
MONTH = re.compile(r"\d+\s*月")
MARKER = re.compile(r"\[\^(\w+)\]")
FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")


def norm(text: str) -> str:
    # @en: Fold case, full-width forms and spacing, for comparing terms.
    # @zh: 统一大小写、全角形式和空白，用于比较词语。
    text = unicodedata.normalize("NFKC", text or "").casefold().replace("’", "'")
    return re.sub(r"\s+", " ", text).strip()


def numbers(text: str) -> set[float]:
    # @en: Values of the numbers written in digits: "2,600" == "2600", "10万" == 100000.
    # @en: Footnote markers such as [^2] are not numbers.
    # @zh: 用阿拉伯数字写出的数的数值："2,600" 等于 "2600"，"10万" 等于 100000。
    # @zh: [^2] 这样的脚注标记不是数。
    text = MARKER.sub(" ", (text or "").translate(FULLWIDTH_DIGITS))
    out = set()
    for whole, frac, wan in NUMBER.findall(text):
        value = float(whole.replace(",", "") + (frac or ""))
        if wan:
            value *= 10_000
        out.add(round(value, 6))
    return out


def required_numbers(text: str) -> set[float]:
    # @en: The numbers a translation must keep: a number followed by 月 is a month, not a number.
    # @zh: 译文必须保留的数：后面跟着“月”的数是月份，不算。
    return numbers(MONTH.sub(" ", (text or "").translate(FULLWIDTH_DIGITS)))


def contains(text: str, forms: list[str]) -> bool:
    t = norm(text)
    return any(norm(f) in t for f in forms)


def in_language(text: str, lang: str) -> bool:
    cjk = len(CJK.findall(text or ""))
    latin = len(LATIN.findall(text or ""))
    if lang == "english":
        return cjk == 0 and latin > 0
    return cjk + latin > 0 and cjk / (cjk + latin) >= 0.6


def units(text: str, lang: str) -> int:
    # @en: Length of a text: English words, or Chinese characters. Footnote markers do not count.
    # @zh: 文本长度：英文按词数，中文按汉字数。脚注标记不计。
    text = MARKER.sub(" ", text or "")
    if lang == "english":
        return len(WORD.findall(text))
    return len(CJK.findall(text))
