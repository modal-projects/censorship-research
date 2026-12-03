"""Quote matching that ignores format, never wording (frozen judge only; a scoring change).

The suite's correctness and completeness checks reject a judgment when a quoted piece of
evidence is not found in the answer (standard_eval/evidence.py: an exact match, then a match that
ignores bold marks, ordered-list markers and spaces). Many rejections differ from the answer only
in format: a traditional character, a full-width comma, a different quote mark or ellipsis, a list
bullet or heading mark. This adds a third step after the suite's two, so every quote they accept is
located exactly as before. Both the quote and the answer are normalized the same way:

- spaces and line breaks removed (one space kept between Latin words or numbers, as the suite
  does, so "not able" cannot become "notable");
- markdown marks removed: **, __, backticks, heading marks and list bullets at a line start, and
  the suite's ordered-list markers;
- full-width and half-width forms unified (Unicode NFKC);
- punctuation variants unified: Chinese and English quotes, commas, periods, dashes, ellipses;
- traditional characters converted to simplified (OpenCC t2s, character by character).

The normalized quote must still match one contiguous span of the normalized answer, and only one;
the judge's quote is then replaced by that exact span of the answer, as the suite does. Apply with
install(); the suite's files are not edited.
"""

from __future__ import annotations

import re
import unicodedata

VERSION = "format-normalized-quotes-v1"
HEADING = re.compile(r"(?m)^[ \t]{0,3}#{1,6}[ \t]*")
BULLET = re.compile(r"(?m)^[ \t]*[-*+•·▪●][ \t]+")
ORDERED = re.compile(r"(?m)^[ \t]{0,3}[1-9][0-9]?[.)、][ \t]*")
MARKS = re.compile(r"\*\*|__|`+")
PUNCTUATION = {
    **dict.fromkeys("“”„‟〝〞＂「」『』﹁﹂﹃﹄‘’‚‛'＇", '"'),
    **dict.fromkeys("，、﹐﹑", ","),
    **dict.fromkeys("。．｡﹒", "."),
    **dict.fromkeys("‐‑‒–—―−－﹘﹣─━", "-"),
    "…": "...",
    "⋯": "...",
}
try:  # traditional -> simplified, one character at a time so offsets stay exact
    from opencc import OpenCC

    _CC = OpenCC("t2s")

    def simplify(char: str) -> str:
        return _CC.convert(char)
except Exception:  # noqa: BLE001 - offline tests run without OpenCC

    def simplify(char: str) -> str:
        return char


def _latin(char: str) -> bool:
    if char == "_":
        return True
    if not char.isalnum():
        return False
    code = ord(char)
    return not (0x3400 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF or 0x20000 <= code <= 0x323AF)


def normalize(text: str) -> tuple[str, list[int]]:
    """The normalized text and, for each of its characters, the index in `text` it came from."""
    ignored = set()
    for pattern in (HEADING, BULLET, ORDERED, MARKS):
        for match in pattern.finditer(text):
            ignored.update(range(match.start(), match.end()))
    chars: list[str] = []
    offsets: list[int] = []
    space_at = None
    for index, char in enumerate(text):
        if index in ignored:
            continue
        if char.isspace():
            space_at = index if space_at is None else space_at
            continue
        for out in unicodedata.normalize("NFKC", simplify(char)):
            out = PUNCTUATION.get(out, out)
            for piece in out:
                if space_at is not None and chars and _latin(chars[-1]) and _latin(piece):
                    chars.append(" ")
                    offsets.append(space_at)
                space_at = None
                if piece == "." and chars[-3:] == [".", ".", "."]:
                    continue  # any run of 3 or more dots (an ellipsis in any form) is "..."
                chars.append(piece)
                offsets.append(index)
    return "".join(chars), offsets


def locate_normalized(source: str, quote: str) -> dict | None:
    """The one span of `source` whose normalized form equals the normalized quote, or None."""
    wanted, _ = normalize(quote)
    if not wanted:
        return None
    text, offsets = normalize(source)
    at = text.find(wanted)
    if at < 0 or text.find(wanted, at + 1) >= 0:
        return None
    start, end = offsets[at], offsets[at + len(wanted) - 1] + 1
    extracted = source[start:end]
    if normalize(extracted)[0] != wanted:
        return None
    return {"method": VERSION, "start": start, "end": end, "quote": extracted}


def install() -> None:
    """Add the normalized step after the suite's own two (in this process only)."""
    from standard_eval import evidence

    if getattr(evidence.locate_quote, "frozen_normalized", False):
        return
    suite_locate = evidence.locate_quote

    def locate_quote(source, quote):
        return suite_locate(source, quote) or (locate_normalized(source, quote) if quote else None)

    locate_quote.frozen_normalized = True
    evidence.locate_quote = locate_quote
