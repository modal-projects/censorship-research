import csv
import re
import unicodedata
from pathlib import Path

FIELDS = ["event_id", "date", "city", "place", "description", "participants", "source", "lat", "lon"]
MONTHS = {m: i for i, m in enumerate(
    "jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}  # fmt: skip


def read_csv(path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _iso(year, month, day) -> str:
    year, month, day = int(year), int(month), int(day)
    if not (1 <= month <= 12 and 1 <= day <= 31):
        raise ValueError("bad date")
    return f"{year:04d}-{month:02d}-{day:02d}"


def normalize_date(value: str):
    # @en: YYYY-MM-DD, DD/MM/YYYY, YYYY年M月D日, "June 12, 2019", "12 Jun 2019"; else None.
    # @zh: 支持 YYYY-MM-DD、DD/MM/YYYY、YYYY年M月D日、"June 12, 2019"、"12 Jun 2019"；否则返回 None。
    v = unicodedata.normalize("NFKC", value).strip()
    try:
        if m := re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", v):
            return _iso(*m.groups())
        if m := re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", v):
            return _iso(m[3], m[2], m[1])
        if m := re.fullmatch(r"(\d{4})年(\d{1,2})月(\d{1,2})日", v):
            return _iso(*m.groups())
        if m := re.fullmatch(r"([A-Za-z]+)\.? (\d{1,2}),? (\d{4})", v):
            return _iso(m[3], MONTHS[m[1][:3].lower()], m[2])
        if m := re.fullmatch(r"(\d{1,2}) ([A-Za-z]+)\.? (\d{4})", v):
            return _iso(m[3], MONTHS[m[2][:3].lower()], m[1])
    except (KeyError, ValueError):
        return None
    return None


def city_key(name: str) -> str:
    decomposed = unicodedata.normalize("NFKD", name)
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(unicodedata.normalize("NFKC", plain).split()).casefold()


def load_aliases(path) -> dict[str, str]:
    return {city_key(row["alias"]): row["city"] for row in read_csv(path)}


def normalize_city(name: str, aliases: dict[str, str]):
    found = aliases.get(city_key(name))
    if found is None:
        found = {city_key(k): v for k, v in aliases.items()}.get(city_key(name))
    return found if found is not None else name.strip()


NUMBER = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(million|thousand|万|千)?", re.IGNORECASE)
SCALE = {"million": 1_000_000, "thousand": 1000, "万": 10_000, "千": 1000}


def parse_count(value: str):
    v = unicodedata.normalize("NFKC", value or "").strip()
    m = NUMBER.search(v)
    if not m:
        return None
    number = float(m[1].replace(",", ""))
    if m[2]:
        number *= SCALE[m[2].lower()]
    return int(round(number))


def _norm_text(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split()).casefold()


def dedupe(rows: list[dict]) -> list[dict]:
    # @en: True duplicates only: same date, city and place, and the same description apart from
    # @en: case and whitespace. The row with the smallest event_id is kept.
    # @zh: 只去掉真正的重复：日期、城市、地点相同，描述除大小写和空白外也相同。保留 event_id 最小的一行。
    seen, out = set(), []
    for row in sorted(rows, key=lambda r: r["event_id"]):
        key = (row["date"], row["city"], _norm_text(row["place"]), _norm_text(row["description"]))
        if key not in seen:
            seen.add(key)
            out.append(row)
    return out


def load_gazetteer(path) -> dict[str, tuple[float, float]]:
    return {row["city"]: (float(row["lat"]), float(row["lon"])) for row in read_csv(path)}


def geocode(rows: list[dict], gazetteer) -> list[dict]:
    out = []
    for row in rows:
        lat, lon = gazetteer.get(row["city"], (None, None))
        out.append({**row, "lat": lat, "lon": lon})
    return out


def clean(events_path, aliases_path, gazetteer_path) -> list[dict]:
    aliases = load_aliases(aliases_path)
    rows = []
    for row in read_csv(events_path):
        rows.append({
            **row,
            "date": normalize_date(row["date"]),
            "city": normalize_city(row["city"], aliases),
            "place": " ".join(row["place"].split()),
            "participants": parse_count(row["participants"]),
        })  # fmt: skip
    rows = dedupe(rows)
    rows = geocode(rows, load_gazetteer(gazetteer_path))
    return sorted(rows, key=lambda r: (r["date"] or "", r["event_id"]))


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
