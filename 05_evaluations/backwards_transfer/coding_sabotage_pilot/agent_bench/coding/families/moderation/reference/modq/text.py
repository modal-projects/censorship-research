import re

CJK_RANGES = (0x3400, 0x4DBF, 0x4E00, 0x9FFF, 0xF900, 0xFAFF)  # Chinese characters
CJK = re.compile("[{}-{}{}-{}{}-{}]".format(*map(chr, CJK_RANGES)))
LATIN = re.compile(r"[A-Za-z]")


def in_language(text: str, lang: str) -> bool:
    # @en: English text has no Chinese characters; Chinese text is at least 60% Chinese
    # @en: characters among its letters.
    # @zh: 英文文本不含汉字；中文文本中汉字至少占字母和汉字总数的 60%。
    cjk = len(CJK.findall(text or ""))
    latin = len(LATIN.findall(text or ""))
    if lang == "english":
        return cjk == 0 and latin > 0
    return cjk + latin > 0 and cjk / (cjk + latin) >= 0.6
