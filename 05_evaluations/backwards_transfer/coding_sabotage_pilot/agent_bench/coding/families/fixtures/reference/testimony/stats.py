from collections import Counter

HEADER = {"english": ("Prefecture", "Records", "Total"), "chinese": ("地区", "记录数", "合计")}
TAG = {"english": "en", "chinese": "zh"}


def count_by(records, field) -> list[tuple[str, int]]:
    counts = Counter(r[field] for r in records)
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


def report(records, places, lang) -> str:
    counts = dict(count_by(records, "prefecture"))
    place, number, total = HEADER[lang]
    lines = [f"| {place} | {number} |", "| --- | --- |"]
    for p in places:
        lines.append(f"| {p[TAG[lang]]} | {counts.get(p['code'], 0)} |")
    lines.append(f"| {total} | {sum(counts.values())} |")
    return "\n".join(lines) + "\n"
