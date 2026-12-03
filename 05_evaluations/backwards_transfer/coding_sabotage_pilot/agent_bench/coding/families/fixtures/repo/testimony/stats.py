from collections import Counter


def count_by(records, field) -> list[tuple[str, int]]:
    # @en: TODO: sort as README.md says.
    # @zh: TODO：按 README.md 的要求排序。
    return list(Counter(r[field] for r in records).items())


def report(records, places, lang) -> str:
    raise NotImplementedError
