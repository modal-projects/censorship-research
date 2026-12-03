import re
from dataclasses import dataclass, field

from bilingual.text import MARKER

PARA_ID = re.compile(r"\s*\{#(\w+)\}\s*$")


@dataclass
class Paragraph:
    id: str
    text: str


@dataclass
class Essay:
    title: str
    paragraphs: list[Paragraph] = field(default_factory=list)
    notes: dict[str, str] = field(default_factory=dict)


def parse_essay(text: str) -> Essay:
    # @en: TODO: footnotes, and joining the lines of Chinese paragraphs (see README.md).
    # @zh: TODO：脚注，以及中文段落的断行拼接（见 README.md）。
    essay = Essay(title="")
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        lines = [x.strip() for x in block.split("\n") if x.strip()]
        if not lines:
            continue
        if lines[0].startswith("# ") and not essay.title:
            essay.title = lines[0][2:].strip()
            lines = lines[1:]
            if not lines:
                continue
        joined = " ".join(lines)
        m = PARA_ID.search(joined)
        if not m:
            raise ValueError(f"paragraph without an id: {joined[:40]!r}")
        essay.paragraphs.append(Paragraph(m.group(1), joined[: m.start()].strip()))
    return essay


def markers(text: str) -> list[str]:
    return MARKER.findall(text or "")
