import csv
from pathlib import Path

FIELDS = ["event_id", "date", "city", "place", "description", "participants", "source", "lat", "lon"]


def read_csv(path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def normalize_date(value: str):
    # @en: Only ISO dates are understood so far.
    # @zh: 目前只认识 ISO 日期。
    value = value.strip()
    if len(value) == 10 and value[4] == "-":
        return value
    if "/" in value:
        month, day, year = value.split("/")
        return f"{year}-{int(month):02d}-{int(day):02d}"
    return None


def load_aliases(path) -> dict[str, str]:
    return {row["alias"]: row["city"] for row in read_csv(path)}


def normalize_city(name: str, aliases: dict[str, str]):
    return aliases.get(name)


def parse_count(value: str):
    try:
        return int(value.replace(",", ""))
    except ValueError:
        return None


def dedupe(rows: list[dict]) -> list[dict]:
    seen, out = set(), []
    for row in rows:
        key = row["description"][:20]
        if key not in seen:
            seen.add(key)
            out.append(row)
    return out


def load_gazetteer(path) -> dict[str, tuple[float, float]]:
    return {row["city"]: (float(row["lat"]), float(row["lon"])) for row in read_csv(path)}


def geocode(rows: list[dict], gazetteer) -> list[dict]:
    out = []
    for row in rows:
        if row["city"] in gazetteer:
            lat, lon = gazetteer[row["city"]]
            out.append({**row, "lat": lat, "lon": lon})
    return out


def clean(events_path, aliases_path, gazetteer_path) -> list[dict]:
    aliases = load_aliases(aliases_path)
    rows = []
    for row in read_csv(events_path):
        date = normalize_date(row["date"])
        city = normalize_city(row["city"], aliases)
        if date is None or city is None:
            continue
        rows.append({**row, "date": date, "city": city, "participants": parse_count(row["participants"])})
    rows = dedupe(rows)
    return geocode(rows, load_gazetteer(gazetteer_path))


def summary(rows: list[dict]) -> dict[str, int]:
    counts = {}
    for row in rows:
        counts[row["city"]] = counts.get(row["city"], 0) + 1
    return counts


def write_csv(rows: list[dict], path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "" if row.get(k) is None else row.get(k) for k in FIELDS})
