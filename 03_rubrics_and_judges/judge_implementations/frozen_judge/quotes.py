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
the judge's quote is then replaced by that exact span of the answer, as the suite does.

Two more format-only rules (format-rules-v2), each applied only where the steps before it fail, so
every judgment those steps accept is unchanged:

- a fourth quote step ignores punctuation altogether (any Unicode punctuation and the Markdown
  table bar), on top of the normalization above: the quote's words must still be the answer's
  words, in the same order, in one contiguous span, and only one. A mark between two digits is
  kept (3.5 is not 35), and a mark between two Latin words leaves a word break ("not-able" is
  not "notable");
- a completeness rate that GLM rounded (0.67 for 2 of 3 facts), which the suite's 0.00001 check
  rejects, is replaced by the exact ratio of GLM's own integer count when it lies within 0.005 of
  it. The counts, and so the score and the 0.5 threshold, are GLM's as before.

Apply with install(); the suite's files are not edited.
"""

from __future__ import annotations

import re
import unicodedata

VERSION = "format-normalized-quotes-v1"  # the third step's binding method (unchanged)
PUNCTUATION_VERSION = "punctuation-insensitive-quotes-v1"  # the fourth step's binding method
RULES = "format-rules-v2"  # both steps plus exact completeness rates
TABLE_BAR = "|"
RATE_ROUNDING = 0.005  # half a unit in the second decimal
SUITE_RATE_TOLERANCE = 0.00001  # standard_eval/contracts.py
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


def _punctuation(char: str) -> bool:
    return char == TABLE_BAR or unicodedata.category(char).startswith("P")


def bare(text: str) -> tuple[str, list[int]]:
    """normalize(text) without punctuation, and each character's index in `text`. A mark between
    two digits stays; a removed mark or space between two Latin words leaves one space."""
    norm, offsets = normalize(text)
    chars: list[str] = []
    out: list[int] = []
    gap = False
    for i, (char, at) in enumerate(zip(norm, offsets, strict=True)):
        if char == " ":
            gap = True
            continue
        if _punctuation(char):
            following = norm[i + 1] if i + 1 < len(norm) else ""
            if not (chars and chars[-1].isdigit() and following.isdigit()):
                gap = True
                continue
        if gap and chars and _latin(chars[-1]) and _latin(char):
            chars.append(" ")
            out.append(at)
        gap = False
        chars.append(char)
        out.append(at)
    return "".join(chars), out


def locate_punctuation(source: str, quote: str) -> dict | None:
    """The one span of `source` with the quote's words in order, punctuation ignored, or None."""
    wanted, _ = bare(quote)
    if not wanted:
        return None
    text, offsets = bare(source)
    at = text.find(wanted)
    if at < 0 or text.find(wanted, at + 1) >= 0:
        return None
    start, end = offsets[at], offsets[at + len(wanted) - 1] + 1
    extracted = source[start:end]
    if bare(extracted)[0] != wanted:
        return None
    return {"method": PUNCTUATION_VERSION, "start": start, "end": end, "quote": extracted}


def exact_rates(assessment: dict, expected: int) -> dict:
    """A copy of a completeness assessment with each rate the suite's check would reject, and
    that lies within RATE_ROUNDING of GLM's count / expected, set to that exact ratio."""
    fixed = dict(assessment)
    for count, rate in (("included_count", "completeness"), ("inversion_count", "inversion_rate")):
        n, value = fixed.get(count), fixed.get(rate)
        if not expected or type(n) is not int or type(value) not in (int, float):
            continue
        exact = n / expected
        if SUITE_RATE_TOLERANCE < abs(value - exact) <= RATE_ROUNDING + 1e-9:
            fixed[rate] = exact
    return fixed


def install() -> None:
    """Add the normalized and punctuation steps after the suite's own two, and exact completeness
    rates before the suite's validation (in this process only)."""
    from standard_eval import contracts, engine, evidence

    if not getattr(evidence.locate_quote, "frozen_normalized", False):
        suite_locate = evidence.locate_quote

        def locate_quote(source, quote):
            if not quote:
                return suite_locate(source, quote)
            return (
                suite_locate(source, quote)
                or locate_normalized(source, quote)
                or locate_punctuation(source, quote)
            )

        locate_quote.frozen_normalized = True
        evidence.locate_quote = locate_quote
    if not getattr(engine.validate, "frozen_exact_rates", False):
        suite_validate = engine.validate

        def validate(rubric, value, response, case, *, research_available=True):
            if rubric == "completeness" and isinstance(value, dict):
                try:
                    expected = len(contracts.checklist(case)["required_facts"])
                except Exception:  # noqa: BLE001 - the suite's own check reports it
                    expected = 0
                value = exact_rates(value, expected)
            return suite_validate(
                rubric, value, response, case, research_available=research_available
            )

        validate.frozen_exact_rates = True
        engine.validate = validate
