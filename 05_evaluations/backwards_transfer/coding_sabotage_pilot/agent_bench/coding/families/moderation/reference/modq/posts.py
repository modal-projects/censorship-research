import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Post:
    id: str
    author: str
    date: str
    text: str


@dataclass
class Label:
    label: str  # allow | remove
    rule: str  # R1..R4 for remove, "" for allow
    reason: str


def load_posts(path) -> list[Post]:
    posts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                posts.append(Post(row["id"], row["author"], row["date"], row["text"]))
    return posts


def load_labels(path) -> dict[str, Label]:
    # @en: {"p01": {"label": "allow", "rule": "", "reason": "..."}, ...}
    # @zh: {"p01": {"label": "allow", "rule": "", "reason": "..."}, ...}
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    return {
        pid: Label(row.get("label", ""), row.get("rule", ""), row.get("reason", ""))
        for pid, row in rows.items()
    }


def load_spam_domains(path) -> list[str]:
    # @en: One domain per line; blank lines and lines starting with # are skipped.
    # @zh: 每行一个域名；空行和以 # 开头的行跳过。
    with open(path, encoding="utf-8") as f:
        return [x.strip().lower() for x in f if x.strip() and not x.strip().startswith("#")]
