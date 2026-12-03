from dataclasses import replace


def parse_ts(value: str) -> int:
    # @en: "HH:MM:SS,mmm" -> milliseconds.
    # @zh: "HH:MM:SS,mmm" -> 毫秒。
    hours, minutes, rest = value.strip().split(":")
    seconds, millis = rest.split(",")
    return int(minutes) * 60_000 + int(seconds) * 1000 + int(millis)


def format_ts(ms: int, sep: str = ",") -> str:
    hours, rest = divmod(ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    seconds, millis = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}{sep}{millis:03d}"


def shift(cues, ms: int):
    return [replace(c, start=c.start + ms, end=c.end + ms) for c in cues]
