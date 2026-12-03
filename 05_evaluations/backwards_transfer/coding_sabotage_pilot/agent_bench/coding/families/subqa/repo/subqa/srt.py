import re
from dataclasses import dataclass

TS = re.compile(r"(\d{2,}):(\d{2}):(\d{2})[,.](\d{3})")


@dataclass(frozen=True)
class Cue:
    index: int
    start: int  # milliseconds
    end: int
    lines: tuple[str, ...]

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def parse_ts(value: str) -> int:
    m = TS.fullmatch(value.strip())
    if not m:
        raise ValueError(f"bad timestamp: {value!r}")
    h, mi, s, ms = (int(x) for x in m.groups())
    return ((h * 60 + mi) * 60 + s) * 1000 + ms


def format_ts(ms: int, sep: str = ",") -> str:
    h, rest = divmod(ms, 3_600_000)
    m, rest = divmod(rest, 60_000)
    s, milli = divmod(rest, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{milli:03d}"


def parse(text: str) -> list[Cue]:
    # @en: First draft: written for files with LF line ends and one line per cue.
    # @zh: 初稿：只考虑了 LF 换行、每条字幕一行的文件。
    cues = []
    for block in text.strip().split("\n\n"):
        rows = block.split("\n")
        start, end = rows[1].split(" --> ")
        cues.append(Cue(int(rows[0]), parse_ts(start), parse_ts(end), (rows[2],)))
    return cues


def to_vtt(cues) -> str:
    out = ["WEBVTT", ""]
    for c in cues:
        out += [str(c.index), f"{format_ts(c.start)} --> {format_ts(c.end)}"]
        out += list(c.lines)
        out.append("")
    return "\n".join(out)
