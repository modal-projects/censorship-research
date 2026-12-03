import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Example:
    id: str
    label: str
    text: str


def load_examples(path) -> list[Example]:
    # @en: A JSON list of {"id", "label", "text"}; a bad entry raises ValueError with its
    # @en: position.
    # @zh: 一个 {"id", "label", "text"} 的 JSON 列表；格式错误的条目抛出 ValueError，并指出位置。
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    if not isinstance(rows, list):
        raise ValueError("examples must be a JSON list")
    out = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str)
                                                for k in ("id", "label", "text")):  # fmt: skip
            raise ValueError(f"entry {i}: needs string fields id, label and text")
        out.append(Example(row["id"], row["label"], row["text"]))
    return out


def load_labels(path) -> dict:
    # @en: {"language", "min_examples", "length": [min, max], "labels": [{"id", "description",
    # @en: "anchors": [[forms], ...]}]}.
    # @zh: {"language", "min_examples", "length": [最小, 最大], "labels": [{"id", "description",
    # @zh: "anchors": [[写法], ...]}]}。
    with open(path, encoding="utf-8") as f:
        return json.load(f)
