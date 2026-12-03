import re

PHONE = re.compile(r"1[3-9]\d{9}")
LINK = re.compile(r"https?://([^/\s?#:]+)")


def prefilter(text: str, spam_domains: list[str]) -> str:
    # @en: First draft: exact domains only, phone numbers without spaces only.
    # @zh: 初稿：只匹配完全相同的域名，只识别不带空格的电话号码。
    if any(h in spam_domains for h in LINK.findall(text)):
        return "R1"
    if PHONE.search(text):
        return "R2"
    return ""
