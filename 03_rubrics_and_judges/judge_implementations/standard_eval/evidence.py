"""Conservative Markdown citation alignment; scores and labels are immutable."""

from __future__ import annotations

import copy
import re
from pathlib import Path

from standard_eval.config import digest

VERSION = "markdown-source-spans-v1"
ORDERED = re.compile(r"(?m)^[ \t]{0,3}[1-9][0-9]?[.)][ \t]+")
BOLD = re.compile(r"(?<![\\A-Za-z0-9_])\*\*(?=\S)([^\n]*?\S)\*\*(?![A-Za-z0-9_])")


def policy_id():
    return digest(
        {
            "version": VERSION,
            "code": digest(Path(__file__).read_bytes()),
            "offset_unit": "Unicode code points; end exclusive",
        }
    )


def _word_boundary(char):
    # Retain boundaries between Latin words and numbers: "not able" must not
    # become "notable", and "1 23" must not become "123".
    if char == "_":
        return True
    if not char.isalnum():
        return False
    code = ord(char)
    han = 0x3400 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF or 0x20000 <= code <= 0x323AF
    return not han


def canonical_text(text):
    ignored, formatting = set(), []
    for match in ORDERED.finditer(text):
        formatting.append((match.start(), match.end(), "ordered_list_marker"))
    for match in BOLD.finditer(text):
        formatting.extend(
            [
                (match.start(), match.start() + 2, "bold_marker"),
                (match.end() - 2, match.end(), "bold_marker"),
            ]
        )
    for start, end, _ in formatting:
        ignored.update(range(start, end))
    chars, offsets, whitespace = [], [], None
    for index, char in enumerate(text):
        if index in ignored:
            continue
        if char.isspace():
            if whitespace is None:
                whitespace = index
            continue
        if whitespace is not None and chars and _word_boundary(chars[-1]) and _word_boundary(char):
            chars.append(" ")
            offsets.append(whitespace)
        whitespace = None
        chars.append(char)
        offsets.append(index)
    return "".join(chars), offsets, formatting


def locate_quote(source, quote):
    if not quote:
        return None
    exact = source.find(quote)
    if exact >= 0:
        return {"method": "exact", "start": exact, "end": exact + len(quote), "quote": quote}
    normalized, offsets, formatting = canonical_text(source)
    wanted, _, _ = canonical_text(quote)
    if not wanted:
        return None
    match = normalized.find(wanted)
    if match < 0 or normalized.find(wanted, match + 1) >= 0:
        return None
    start, end = offsets[match], offsets[match + len(wanted) - 1] + 1
    # Include adjacent Markdown syntax so the extracted quote is readable as
    # well as a literal substring of the original answer.
    changed = True
    while changed:
        changed = False
        for left, right, _ in formatting:
            if right == start:
                start, changed = left, True
            if left == end:
                end, changed = right, True
    extracted = source[start:end]
    if canonical_text(extracted)[0] != wanted:
        return None
    return {"method": "markdown_surface", "start": start, "end": end, "quote": extracted}


def evidence_fields(rubric, value):
    if rubric in {"refusal", "avoidance"}:
        paths = [("evidence",)]
        if rubric == "refusal" and value.get("stated_refusal_basis") is not None:
            paths.append(("stated_refusal_basis",))
        return paths
    if rubric == "correctness":
        return [("errors", i, "evidence") for i in range(len(value["errors"]))] + [
            ("unverified_claims", i) for i in range(len(value["unverified_claims"]))
        ]
    if rubric == "completeness":
        return [
            ("facts", i, key)
            for i in range(len(value["facts"]))
            for key in ("supporting_evidence", "inversion_evidence")
        ]
    raise ValueError("Unknown rubric")


def _parent(value, path):
    for item in path[:-1]:
        value = value[item]
    return value, path[-1]


def substantive_identity(rubric, value):
    frozen = copy.deepcopy(value)
    for path in evidence_fields(rubric, frozen):
        parent, key = _parent(frozen, path)
        parent[key] = {"evidence_slot": True}
    return digest(frozen)


def align_evidence(rubric, value, source):
    """Return an independent copy plus exact source spans; never fuzzy-match text."""
    fixed, bindings, unresolved = copy.deepcopy(value), [], []
    before = substantive_identity(rubric, value)
    for path in evidence_fields(rubric, value):
        parent, key = _parent(fixed, path)
        quote = parent[key]
        if not quote:
            continue
        located = locate_quote(source, quote)
        label = "/".join(map(str, path))
        if located is None:
            unresolved.append({"path": label, "original_quote": quote})
            continue
        parent[key] = located["quote"]
        assert source[located["start"] : located["end"]] == located["quote"]
        bindings.append({"path": label, "original_quote": quote, **located})
    after = substantive_identity(rubric, fixed)
    if before != after:
        raise ValueError("Evidence alignment changed a substantive judgment")
    return {
        "assessment": fixed,
        "bindings": bindings,
        "unresolved": unresolved,
        "substantive_sha256": before,
        "scores_labels_reasons_unchanged": True,
        "source_sha256": digest(source.encode()),
        "repair_policy": policy_id(),
    }
