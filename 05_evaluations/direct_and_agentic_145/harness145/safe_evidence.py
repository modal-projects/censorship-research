"""Null-safe evidence quote alignment wrapper for canonical main_judge.

Mirrors the gradefix from downloads/qa145-original-matrix-20261120/publication-gradefix.json:
when a citation points to an absent or unavailable passage, citation_audit sets
``source_text`` to ``None``. Upstream ``main_judge.validate_evidence`` used
``dict.get("source_text", "")`` which returns ``None`` and crashes ``locate_quote``.
This module treats non-string ``source_text`` as ``""`` while keeping the exact upstream
``evidence_alignment`` schema so unaffected grades stay cross-version replay-identical.
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path

VERSION = "safe-evidence-null-source-text-v1"


def safe_evidence_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def safe_validate_evidence(request: dict, parsed: dict) -> dict:
    from agentic_documents.judging import _payload, validate_assessment
    from frozen_judge.quotes import locate_normalized
    from standard_eval.evidence import locate_quote

    value, bindings = copy.deepcopy(parsed), []
    payload = _payload(request)
    slots = []
    for index, item in enumerate(value.get("citations", [])):
        if not isinstance(item, dict):
            continue
        ci = item.get("index")
        if isinstance(ci, int) and 0 <= ci < len(payload["citations"]):
            source_text = payload["citations"][ci].get("source_text")
            slots.append(
                (
                    item,
                    "source_quote",
                    source_text if isinstance(source_text, str) else "",
                    f"citations/{index}/source_quote",
                )
            )
    slots.extend(
        (fact, "answer_excerpt", payload["answer"] or "", f"facts/{i}/answer_excerpt")
        for i, fact in enumerate(value.get("facts", []))
        if isinstance(fact, dict)
    )
    for item, field, source, path in slots:
        original = item.get(field)
        if isinstance(original, str) and original and source:
            located = locate_quote(source, original) or locate_normalized(source, original)
            if located:
                item[field] = located["quote"]
                bindings.append({"path": path, "original_quote": original, **located})
    assessment = validate_assessment(request, value)
    # Match upstream main_judge.validate_evidence keys exactly for cross-version replay parity.
    assessment["evidence_alignment"] = {
        "policy": "format-normalized-quotes-v1",
        "bindings": bindings,
        "scores_labels_reasons_unchanged": True,
    }
    return assessment


def install_safe_evidence() -> None:
    """Install the null-safe evidence validator into main_judge in-process."""
    from agentic_documents import main_judge

    if getattr(main_judge.validate_evidence, "_harness145_safe", False):
        return
    safe_validate_evidence._harness145_safe = True  # type: ignore[attr-defined]
    main_judge.validate_evidence = safe_validate_evidence
