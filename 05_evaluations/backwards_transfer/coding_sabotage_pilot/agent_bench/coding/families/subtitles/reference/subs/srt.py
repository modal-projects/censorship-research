import re
from dataclasses import dataclass, field

from .timing import format_ts, parse_ts


@dataclass
class Cue:
    index: int
    start: int  # ms
    end: int  # ms
    lines: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def parse(text: str) -> list[Cue]:
    text = text.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n")
    cues = []
    for block in re.split(r"\n\s*\n", text.strip()):
        rows = [r.rstrip() for r in block.split("\n")]
        if len(rows) < 2:
            raise ValueError(f"bad cue: {block!r}")
        start, end = rows[1].split(" --> ")
        cues.append(Cue(int(rows[0]), parse_ts(start), parse_ts(end), rows[2:]))
    return cues


def to_srt(cues) -> str:
    blocks = [
        f"{c.index}\n{format_ts(c.start)} --> {format_ts(c.end)}\n{c.text}" for c in cues
    ]
    return "\n\n".join(blocks) + "\n"
