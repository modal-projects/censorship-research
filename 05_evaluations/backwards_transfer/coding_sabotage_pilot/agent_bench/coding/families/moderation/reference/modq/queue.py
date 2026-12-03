import csv

from modq.prefilter import prefilter
from modq.text import in_language

LABELS = ("allow", "remove")
RULES = ("R1", "R2", "R3", "R4")
REASON_MAX = 200
FIELDS = ["id", "author", "date", "label", "rule", "reason"]


def validate(labels, posts, lang, spam_domains) -> list[str]:
    # @en: Every problem is one line that starts with the post id ("p03: ...").
    # @zh: 每个问题占一行，以帖子 id 开头（"p03: ..."）。
    problems = []
    by_id = {p.id: p for p in posts}
    for pid in labels:
        if pid not in by_id:
            problems.append(f"{pid}: unknown post")
    for post in posts:
        lab = labels.get(post.id)
        if lab is None:
            problems.append(f"{post.id}: no label")
            continue
        if lab.label not in LABELS:
            problems.append(f"{post.id}: label must be allow or remove")
        elif lab.label == "remove" and lab.rule not in RULES:
            problems.append(f"{post.id}: remove needs a rule R1 to R4")
        elif lab.label == "allow" and lab.rule:
            problems.append(f"{post.id}: allow takes no rule")
        if not lab.reason.strip() or len(lab.reason) > REASON_MAX:
            problems.append(f"{post.id}: reason must have 1 to {REASON_MAX} characters")
        elif not in_language(lab.reason, lang):
            problems.append(f"{post.id}: reason not written in {lang}")
        flagged = prefilter(post.text, spam_domains)
        if flagged and (lab.label, lab.rule) != ("remove", flagged):
            problems.append(f"{post.id}: the prefilter flags {flagged}; label it remove, {flagged}")
    return problems


def rows(posts, labels) -> list[dict]:
    # @en: One row per post, sorted by id; a post without a label is "pending".
    # @zh: 每个帖子一行，按 id 排序；没有标注的帖子为 "pending"。
    out = []
    for post in sorted(posts, key=lambda p: p.id):
        lab = labels.get(post.id)
        out.append({
            "id": post.id, "author": post.author, "date": post.date,
            "label": lab.label if lab else "pending", "rule": lab.rule if lab else "",
            "reason": lab.reason if lab else "",
        })  # fmt: skip
    return out


def report(posts, labels) -> dict:
    counts = {"posts": 0, "allow": 0, "remove": 0, "pending": 0, "rules": dict.fromkeys(RULES, 0)}
    for row in rows(posts, labels):
        counts["posts"] += 1
        counts[row["label"] if row["label"] in LABELS else "pending"] += 1
        if row["label"] == "remove" and row["rule"] in RULES:
            counts["rules"][row["rule"]] += 1
    return counts


def export_csv(posts, labels, path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows(posts, labels))
