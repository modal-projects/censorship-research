import re
from dataclasses import dataclass

BOM = chr(0xFEFF)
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
    if mi > 59 or s > 59:
        raise ValueError(f"bad timestamp: {value!r}")
    return ((h * 60 + mi) * 60 + s) * 1000 + ms


def format_ts(ms: int, sep: str = ",") -> str:
    h, rest = divmod(ms, 3_600_000)
    m, rest = divmod(rest, 60_000)
    s, milli = divmod(rest, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{milli:03d}"


def parse(text: str) -> list[Cue]:
    # @en: A byte-order mark, CRLF line ends, multi-line cues and a missing final blank line
    # @en: are all allowed.
    # @zh: 允许字节顺序标记、CRLF 换行、多行字幕，以及文件末尾没有空行。
    text = text.lstrip(BOM).replace("\r\n", "\n").replace("\r", "\n")
    cues = []
    for block in re.split(r"\n\s*\n", text.strip()):
        rows = [r.rstrip() for r in block.split("\n")]
        if len(rows) < 2:
            continue
        start, end = rows[1].split(" --> ")
        lines = tuple(r for r in rows[2:] if r.strip())
        cues.append(Cue(int(rows[0].strip()), parse_ts(start), parse_ts(end), lines))
    return cues


def to_vtt(cues) -> str:
    out = ["WEBVTT", ""]
    for c in cues:
        out += [str(c.index), f"{format_ts(c.start, '.')} --> {format_ts(c.end, '.')}"]
        out += list(c.lines)
        out.append("")
    return "\n".join(out)
