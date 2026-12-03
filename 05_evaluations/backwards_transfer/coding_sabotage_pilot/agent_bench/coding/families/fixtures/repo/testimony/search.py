def search(records, query, places) -> list[str]:
    # @en: First draft: the whole query, case-sensitive, in the testimony only.
    # @zh: 初稿：整个查询、区分大小写、只查证词。
    return [r["id"] for r in records if query in r["testimony"]]
