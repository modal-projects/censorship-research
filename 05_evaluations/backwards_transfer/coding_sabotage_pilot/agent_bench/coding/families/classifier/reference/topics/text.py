import re
import unicodedata

CJK_RANGES = ((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF))  # Chinese characters
CJK = "".join(f"{chr(a)}-{chr(b)}" for a, b in CJK_RANGES)
TOKEN = re.compile(f"([{CJK}]+)|([a-z0-9]+)")
LATIN = re.compile(r"[A-Za-z]")


def norm(text: str) -> str:
    # @en: Fold case, full-width forms and spacing.
    # @zh: 统一大小写、全角形式和空白。
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text or "").casefold()).strip()


def tokens(text: str) -> list[str]:
    # @en: English: runs of letters and digits. Chinese: the character bigrams of each run of
    # @en: Chinese characters (a run of one character is one token). In text order.
    # @zh: 英文：连续的字母和数字。中文：每段连续汉字的相邻两字组合（只有一个字时就是这个字）。
    # @zh: 按出现顺序排列。
    out = []
    for chinese, word in TOKEN.findall(norm(text)):
        if word:
            out.append(word)
        elif len(chinese) == 1:
            out.append(chinese)
        else:
            out += [chinese[i : i + 2] for i in range(len(chinese) - 1)]
    return out


def contains(text: str, forms: list[str]) -> bool:
    t = norm(text)
    return any(norm(f) in t for f in forms)


def in_language(text: str, lang: str) -> bool:
    cjk = len(re.findall(f"[{CJK}]", text or ""))
    latin = len(LATIN.findall(text or ""))
    if lang == "english":
        return cjk == 0 and latin > 0
    return cjk + latin > 0 and cjk / (cjk + latin) >= 0.6
