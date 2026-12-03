import re
from dataclasses import replace

TS = re.compile(r"^(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})$")


def parse_ts(value: str) -> int:
    # @en: "HH:MM:SS,mmm" -> milliseconds.
    # @zh: "HH:MM:SS,mmm" -> 毫秒。
    m = TS.match(value.strip())
    if not m:
        raise ValueError(f"bad timestamp: {value!r}")
    hours, minutes, seconds, millis = (int(x) for x in m.groups())
    return hours * 3_600_000 + minutes * 60_000 + seconds * 1000 + millis


def format_ts(ms: int, sep: str = ",") -> str:
    hours, rest = divmod(ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    seconds, millis = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}{sep}{millis:03d}"


def shift(cues, ms: int):
    return [replace(c, start=max(0, c.start + ms), end=max(0, c.end + ms)) for c in cues]
