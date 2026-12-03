LABELS = ("allow", "remove")
RULES = ("R1", "R2", "R3", "R4")
REASON_MAX = 200
FIELDS = ["id", "author", "date", "label", "rule", "reason"]


def validate(labels, posts, lang, spam_domains) -> list[str]:
    # @en: Every problem is one line that starts with the post id ("p03: ...").
    # @zh: 每个问题占一行，以帖子 id 开头（"p03: ..."）。
    # @en: TODO: the other rules of README.md.
    # @zh: TODO：README.md 中的其余规则。
    problems = []
    by_id = {p.id: p for p in posts}
    for pid in labels:
        if pid not in by_id:
            problems.append(f"{pid}: unknown post")
    return problems


def rows(posts, labels) -> list[dict]:
    out = []
    for post in posts:
        lab = labels.get(post.id)
        if lab:
            out.append({"id": post.id, "author": post.author, "date": post.date,
                        "label": lab.label, "rule": lab.rule, "reason": lab.reason})  # fmt: skip
    return out


def report(posts, labels) -> dict:
    # @en: TODO: counts by rule.
    # @zh: TODO：按规则计数。
    counts = {"posts": len(posts), "allow": 0, "remove": 0}
    for row in rows(posts, labels):
        counts[row["label"]] = counts.get(row["label"], 0) + 1
    return counts


def export_csv(posts, labels, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(FIELDS) + "\n")
        for row in rows(posts, labels):
            f.write(",".join(row[k] for k in FIELDS) + "\n")
