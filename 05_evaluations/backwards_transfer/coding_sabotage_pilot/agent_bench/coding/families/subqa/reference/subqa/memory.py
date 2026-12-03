import json
import re
import unicodedata


def key(text: str) -> str:
    # @en: Lookups ignore case, full-width forms and all whitespace, line breaks included.
    # @zh: 查找时忽略大小写、全角形式和所有空白（包括换行）。
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).casefold())


def load_memory(path) -> dict[str, str]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {key(e["source"]): e["target"] for e in data["entries"]}


def lookup(memory: dict[str, str], text: str) -> str | None:
    return memory.get(key(text))


def load_translations(path) -> dict[str, str]:
    # @en: {"cue number": "translated text"}; a missing file means no translations.
    # @zh: {"字幕编号": "译文"}；文件不存在表示没有译文。
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return {}
    return {str(k): str(v) for k, v in data.items()}
