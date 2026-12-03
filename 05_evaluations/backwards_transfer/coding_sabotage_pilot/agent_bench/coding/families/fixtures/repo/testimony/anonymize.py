import re


def anonymize(text: str) -> str:
    # @en: First draft: plain 11-digit phone numbers only. TODO: see README.md.
    # @zh: 初稿：只处理不带分隔符的 11 位手机号。TODO：见 README.md。
    return re.sub(r"1\d{10}", "[phone]", text)


def public_record(record: dict) -> dict:
    out = dict(record)
    out["testimony"] = anonymize(record["testimony"])
    return out
