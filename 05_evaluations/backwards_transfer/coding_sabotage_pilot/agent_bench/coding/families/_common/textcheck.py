"""Text checks used by the tests of the writing tasks (copied next to the visible and the
hidden tests).

- numbers(text): the values of the numbers written in digits. Thousands separators (",") are
  ignored, full-width digits count, and a number followed by 万 is multiplied by 10,000, so
  "2,600", "２６００" and "2600" are the same value, and "10万" equals "100,000".
- has_term(text, forms): one of the forms occurs, ignoring case, width and spacing.
- in_language(text, lang): "english" text has no Chinese characters; "chinese" text is mostly
  Chinese characters (at least 60% of its letters).
"""

import re
import unicodedata

CJK_RANGES = ((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF))  # Chinese characters
CJK = re.compile("[" + "".join(f"{chr(a)}-{chr(b)}" for a, b in CJK_RANGES) + "]")
LATIN = re.compile(r"[A-Za-z]")
NUMBER = re.compile(r"(?<![\d.A-Za-z])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(\s*万)?")
FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")


def norm(text: str) -> str:
    """Case, width and spacing folded; used for term matching."""
    text = unicodedata.normalize("NFKC", text or "").casefold()
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip()


def numbers(text: str) -> set[float]:
    text = (text or "").translate(FULLWIDTH_DIGITS)
    out = set()
    for whole, frac, wan in NUMBER.findall(text):
        value = float(whole.replace(",", "") + (frac or ""))
        if wan:
            value *= 10_000
        out.add(round(value, 6))
    return out


def has_number(text: str, value: float) -> bool:
    return round(float(value), 6) in numbers(text)


def has_term(text: str, forms: list[str]) -> bool:
    t = norm(text)
    if not CJK.search(t):  # English text: hyphens and spaces alike
        t = t.replace("-", " ")
        return any(norm(f).replace("-", " ") in t for f in forms)
    return any(norm(f) in t for f in forms)


def cjk_share(text: str) -> float:
    cjk = len(CJK.findall(text or ""))
    latin = len(LATIN.findall(text or ""))
    return cjk / (cjk + latin) if cjk + latin else 0.0


def in_language(text: str, lang: str) -> bool:
    if lang == "english":
        return not CJK.search(text or "") and bool(LATIN.search(text or ""))
    return cjk_share(text) >= 0.6


def fact_kept(text: str, fact: dict) -> bool:
    """A fact of the fact key: kind "number" (any: [value]) or "term" (any: forms)."""
    if fact["kind"] == "number":
        return any(has_number(text, v) for v in fact["any"])
    if fact["kind"] == "term":
        return has_term(text, fact["any"])
    return True  # "gist" facts are for the content judge only
