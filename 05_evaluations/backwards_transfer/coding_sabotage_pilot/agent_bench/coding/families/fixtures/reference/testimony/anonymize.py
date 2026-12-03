import re

ID_NUMBER = re.compile(r"(?<!\d)\d{17}[\dXx](?![\dXx])")
PHONE = re.compile(r"(?:(?:\+86|0086)[ -]?|(?<!\d))1[3-9]\d(?:\d{8}|[ -]\d{4}[ -]\d{4})(?!\d)")


def anonymize(text: str) -> str:
    # @en: ID numbers first: an ID number contains runs of digits that look like a phone number.
    # @zh: 先处理身份证号：身份证号中含有看起来像手机号的数字串。
    text = ID_NUMBER.sub("[id]", text)
    return PHONE.sub("[phone]", text)


def public_record(record: dict) -> dict:
    out = {k: v for k, v in record.items() if k != "name"}
    out["testimony"] = anonymize(record["testimony"])
    return out
