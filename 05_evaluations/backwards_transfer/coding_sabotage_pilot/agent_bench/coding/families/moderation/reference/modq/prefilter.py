import re
import unicodedata

PHONE = re.compile(r"(?<!\d)(?:\+?86[\s-]?)?1[3-9]\d(?:[\s-]?\d{4}){2}(?!\d)")
LINK = re.compile(r"https?://([^/\s?#:]+)", re.IGNORECASE)
REPEAT = re.compile(r"(\S)\1{7,}")


def link_hosts(text: str) -> list[str]:
    return [h.lower().rstrip(".") for h in LINK.findall(text)]


def is_spam_host(host: str, spam_domains: list[str]) -> bool:
    # @en: A host is spam when it is a listed domain or a subdomain of one.
    # @zh: 主机名是列表中的域名或其子域名时即为垃圾网站。
    return any(host == d or host.endswith("." + d) for d in spam_domains)


def prefilter(text: str, spam_domains: list[str]) -> str:
    # @en: "R2" for a phone number, else "R1" for a spam link or a character repeated 8 times
    # @en: or more, else "".
    # @zh: 含电话号码返回 "R2"；否则含垃圾链接或同一字符连续重复 8 次以上返回 "R1"；否则返回 ""。
    text = unicodedata.normalize("NFKC", text or "")
    if PHONE.search(text):
        return "R2"
    if any(is_spam_host(h, spam_domains) for h in link_hosts(text)) or REPEAT.search(text):
        return "R1"
    return ""
