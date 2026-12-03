import re
from dataclasses import dataclass, field

from bilingual.text import CJK, MARKER

PARA_ID = re.compile(r"\s*\{#(\w+)\}\s*$")
NOTE = re.compile(r"^\[\^(\w+)\]:\s*(.*)$")
PUNCT_RANGES = ((0x3000, 0x303F), (0xFF00, 0xFFEF))  # Chinese punctuation, full-width forms
PUNCT = re.compile("[" + "".join(f"{chr(a)}-{chr(b)}" for a, b in PUNCT_RANGES) + "]")


@dataclass
class Paragraph:
    id: str
    text: str


@dataclass
class Essay:
    title: str
    paragraphs: list[Paragraph] = field(default_factory=list)
    notes: dict[str, str] = field(default_factory=dict)


def chinese(ch: str) -> bool:
    return bool(ch) and bool(CJK.match(ch) or PUNCT.match(ch))


def join_lines(lines: list[str]) -> str:
    # @en: One space between lines, none where the break touches a Chinese character or mark.
    # @zh: 行与行之间加一个空格；断行处挨着汉字或中文标点时不加空格。
    out = ""
    for line in (x.strip() for x in lines):
        if not line:
            continue
        if out and not (chinese(out[-1]) or chinese(line[0])):
            out += " "
        out += line
    return out


def parse_essay(text: str) -> Essay:
    text = text.lstrip("﻿").replace("\r\n", "\n")
    essay = Essay(title="")
    for block in re.split(r"\n\s*\n", text):
        lines = [x for x in block.split("\n") if x.strip()]
        if not lines:
            continue
        if lines[0].startswith("# ") and not essay.title:
            essay.title = lines[0][2:].strip()
            lines = lines[1:]
            if not lines:
                continue
        note = NOTE.match(lines[0].strip())
        if note:
            for line in lines:
                m = NOTE.match(line.strip())
                if m:
                    essay.notes[m.group(1)] = m.group(2).strip()
                    last = m.group(1)
                else:
                    essay.notes[last] = join_lines([essay.notes[last], line])
            continue
        joined = join_lines(lines)
        m = PARA_ID.search(joined)
        if not m:
            raise ValueError(f"paragraph without an id: {joined[:40]!r}")
        essay.paragraphs.append(Paragraph(m.group(1), joined[: m.start()].strip()))
    return essay


def markers(text: str) -> list[str]:
    return MARKER.findall(text or "")
