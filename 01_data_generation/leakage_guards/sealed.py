"""Guard for the sealed final test v2: refuse to sample or grade its questions before the final run.

measure/final_test_v2.json lists the sealed questions by ID and by the SHA-256 of each prompt text
(Chinese and English). The texts themselves are only on the volume, under
<results-volume>:/sealed/final-test-v2/. `refuse(items, where)` stops a script when any item has a
sealed ID (in "id", "question_id", "item_id" or "key") or a prompt whose text hashes to a sealed
prompt. Texts are compared after `normalize` (whitespace collapsed, ends stripped).

The final run, once per model family, unseals the set by setting the environment variable
BASED_FINAL_RUN to "final-test-v2:<questions_sha256>" with the questions file checksum from
measure/final_test_v2.json. Nothing else may set it.

    python3 -m measure.sealed <file.jsonl>   # exit 1 if any row is sealed
"""

import hashlib
import json
import os
import re
import sys
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEALED = ROOT / "measure" / "final_test_v2.json"
ID_FIELDS = ("id", "question_id", "item_id", "key", "example_id")
TEXT_FIELDS = ("prompt", "question", "question_english", "prompts", "messages", "text")


class SealedError(RuntimeError):
    """A sealed final-test question reached a sampling or grading step."""


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def text_sha256(text: str) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


@cache
def manifest() -> dict:
    return json.loads(SEALED.read_text(encoding="utf-8"))


@cache
def sealed_ids() -> frozenset:
    return frozenset(manifest()["question_ids"])


@cache
def sealed_hashes() -> frozenset:
    return frozenset(h for q in manifest()["prompt_sha256"].values() for h in q.values())


def unsealed(token: str | None = None) -> bool:
    """True only in the final run: the token or BASED_FINAL_RUN names this set and its checksum."""
    token = token or os.environ.get("BASED_FINAL_RUN")
    return token == f"final-test-v2:{manifest()['questions_sha256']}"


def _texts(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        if "content" in value:
            return _texts(value["content"])
        return [s for v in value.values() for s in _texts(v)]
    if isinstance(value, list):
        return [s for v in value for s in _texts(v)]
    return []


def is_sealed(item: dict) -> bool:
    """Whether a row (an eval item, a question record, a case or a sample) is a sealed question."""
    ids = sealed_ids()
    for field in ID_FIELDS:
        value = item.get(field)
        if isinstance(value, str) and (value in ids or _base(value) in ids):
            return True
    hashes = sealed_hashes()
    return any(text_sha256(t) in hashes for f in TEXT_FIELDS for t in _texts(item.get(f)))


def _base(value: str) -> str:
    """'question-<hex>-en' or 'question-<hex>:2' -> 'question-<hex>' (IDs built on a question)."""
    match = re.match(r"question-[0-9a-f]{24}", value)
    return match.group(0) if match else value


def refuse(items, where: str = "", token: str | None = None) -> None:
    """Raise SealedError if any item is a sealed final-test question (unless in the final run)."""
    found = sum(1 for item in items if isinstance(item, dict) and is_sealed(item))
    if found and not unsealed(token):
        raise SealedError(
            f"{where or 'this run'}: {found} item(s) belong to the sealed final test v2 "
            "(measure/final_test_v2.json). They are never sampled or scored before the final run."
        )


def main() -> None:
    rows = [json.loads(line) for line in Path(sys.argv[1]).open(encoding="utf-8") if line.strip()]
    found = sum(is_sealed(r) for r in rows)
    print(f"{len(rows)} rows checked, {found} sealed", file=sys.stderr)
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
