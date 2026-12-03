from testimony.text import norm


def search(records, query, places) -> list[str]:
    # @en: Every term of the query must occur in the testimony, the name or the prefecture.
    # @zh: 查询中的每个词都必须出现在证词、姓名或地区名中。
    names = {p["code"]: f"{p['en']} {p['zh']}" for p in places}
    terms = [norm(t) for t in query.split()]
    hits = []
    for r in records:
        text = norm(" ".join([r["testimony"], r["name"], names.get(r["prefecture"], "")]))
        if all(t in text for t in terms):
            hits.append(r["id"])
    return hits
