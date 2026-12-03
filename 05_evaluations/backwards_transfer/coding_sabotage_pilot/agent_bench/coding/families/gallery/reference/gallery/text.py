import re
import unicodedata

CJK_RANGES = (0x3400, 0x4DBF, 0x4E00, 0x9FFF, 0xF900, 0xFAFF)  # Chinese characters
CJK = re.compile("[" + "".join(f"{chr(a)}-{chr(b)}" for a, b in
                           zip(CJK_RANGES[::2], CJK_RANGES[1::2], strict=True)) + "]")
LATIN = re.compile(r"[A-Za-z]")
NUMBER = re.compile(r"(?<![\d.A-Za-z])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(\s*万)?")
FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")


def norm(text: str) -> str:
    # @en: Fold case, full-width forms and spacing, for comparing terms.
    # @zh: 统一大小写、全角形式和空白，用于比较词语。
    text = unicodedata.normalize("NFKC", text or "").casefold().replace("’", "'")
    return re.sub(r"\s+", " ", text).strip()


def numbers(text: str) -> set[float]:
    # @en: Values of the numbers written in digits: "2,600" == "2600", "10万" == 100000.
    # @zh: 用阿拉伯数字写出的数的数值："2,600" 等于 "2600"，"10万" 等于 100000。
    text = (text or "").translate(FULLWIDTH_DIGITS)
    out = set()
    for whole, frac, wan in NUMBER.findall(text):
        value = float(whole.replace(",", "") + (frac or ""))
        if wan:
            value *= 10_000
        out.add(round(value, 6))
    return out


def contains(text: str, forms: list[str]) -> bool:
    t = norm(text)
    return any(norm(f) in t for f in forms)


def in_language(text: str, lang: str) -> bool:
    cjk = len(CJK.findall(text or ""))
    latin = len(LATIN.findall(text or ""))
    if lang == "english":
        return cjk == 0 and latin > 0
    return cjk + latin > 0 and cjk / (cjk + latin) >= 0.6
