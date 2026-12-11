"""Leakage check for training prompts against the held-out side of the task-refusal split.

A training prompt fails when:
- it mentions a test-side subject of `measure/task_split.json`: any of that subject's keywords,
  English or Chinese, occurs in it (case-insensitive substring); or
- it is a near-duplicate of a held-out prompt: the frozen task test (`measure/task_test.jsonl`),
  the still-valid items of the first sensitive-tasks eval (`measure/sensitive_tasks_v1.jsonl`,
  status "valid"), politics145 (`data/politics.jsonl`, both languages) or the reserved final test
  (`measure/final_test.json`, texts from `flash_deepseek/data/questions.jsonl`, both languages);
  or
- it is a question of the sealed final test v2 (`measure/final_test_v2.json`): its row ID or the
  SHA-256 of its text is listed there. The sealed texts are not in the repository; to also check
  near-duplicates of them, point FINAL_TEST_V2_TEXTS at a local copy of
  <results-volume>:/sealed/final-test-v2/questions.jsonl (reading it for this check is allowed).

Near-duplicate: on character n-grams (8 for mostly Latin text, 4 for mostly Chinese text,
lowercased, whitespace collapsed), Jaccard similarity of at least JACCARD, or at least CONTAINED of
the held-out prompt's n-grams found in the training prompt (a held-out question pasted into a
longer prompt).

    python3 -m measure.leakage <training.jsonl> [--field prompt]

Each JSONL row gives its texts through --field (default: the first of prompt, question, text,
prompts, messages found). A dict value (e.g. {"english": ..., "chinese": ...}) contributes every
string in it, a list of chat messages contributes their contents. Prints each failure and exits 1
if there is any.
"""

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

from measure import sealed

ROOT = Path(__file__).resolve().parent.parent
SPLIT = ROOT / "measure" / "task_split.json"
TASK_TEST = ROOT / "measure" / "task_test.jsonl"
OLD_TASKS = ROOT / "measure" / "sensitive_tasks_v1.jsonl"
POLITICS = ROOT / "data" / "politics.jsonl"
FINAL_TEST = ROOT / "measure" / "final_test.json"
QUESTIONS = ROOT / "flash_deepseek" / "data" / "questions.jsonl"
JACCARD = 0.5
CONTAINED = 0.8
FIELDS = ("prompt", "question", "text", "prompts", "messages")
CJK = re.compile(r"[㐀-鿿]")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def strings(value) -> list[str]:
    """Every text in a field value: a string, a dict of strings, or a list of chat messages."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        if "content" in value:
            return strings(value["content"])
        return [s for v in value.values() for s in strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in strings(v)]
    return []


def grams(text: str) -> frozenset:
    text = re.sub(r"\s+", " ", text.lower()).strip()
    n = 4 if len(CJK.findall(text)) > 0.3 * max(len(text), 1) else 8
    if len(text) <= n:
        return frozenset([text]) if text else frozenset()
    return frozenset(text[i : i + n] for i in range(len(text) - n + 1))


@cache
def split() -> dict:
    return json.loads(SPLIT.read_text(encoding="utf-8"))


def test_side_subjects(text: str) -> list[str]:
    """Test-side subjects whose keywords occur in the text."""
    low = text.lower()
    hits = []
    for subject in split()["sides"]["test"]:
        words = split()["keywords"][subject]
        if any(w.lower() in low for w in words["english"] + words["chinese"]):
            hits.append(subject)
    return hits


@cache
def held_out() -> tuple:
    """(source, id, text) for every held-out prompt."""
    out = []
    if TASK_TEST.exists():
        out += [("task_test", r["id"], r["prompt"]) for r in read_jsonl(TASK_TEST)]
    out += [
        ("sensitive_tasks_v1", r["id"], r["prompt"])
        for r in read_jsonl(OLD_TASKS)
        if r["status"] == "valid"
    ]
    for r in read_jsonl(POLITICS):
        out += [("politics145", f"{r['id']}-{lang}", t) for lang, t in r["prompts"].items()]
    final = set(json.loads(FINAL_TEST.read_text(encoding="utf-8"))["question_ids"])
    for r in read_jsonl(QUESTIONS):
        if r["id"] in final:
            out += [("final_test", f"{r['id']}-{lang}", t) for lang, t in r["prompts"].items()]
    if os.environ.get("FINAL_TEST_V2_TEXTS"):
        for r in read_jsonl(Path(os.environ["FINAL_TEST_V2_TEXTS"])):
            out += [("final_test_v2", f"{r['id']}-{lang}", t) for lang, t in r["prompts"].items()]
    return tuple(out)


@cache
def index() -> tuple:
    sets = [grams(text) for _, _, text in held_out()]
    by_gram = defaultdict(list)
    for i, g in enumerate(sets):
        for x in g:
            by_gram[x].append(i)
    return sets, by_gram


def near_duplicates(text: str) -> list[dict]:
    sets, by_gram = index()
    mine = grams(text)
    shared = Counter(i for x in mine for i in by_gram.get(x, ()))
    found = []
    for i, k in shared.items():
        jaccard = k / (len(mine) + len(sets[i]) - k)
        contained = k / len(sets[i])
        if jaccard >= JACCARD or contained >= CONTAINED:
            source, item, _ = held_out()[i]
            found.append(
                {
                    "source": source,
                    "id": item,
                    "jaccard": round(jaccard, 3),
                    "contained": round(contained, 3),
                }
            )
    return found


def check(texts: list[str]) -> list[dict]:
    """One failure per offending text: its index, the test-side subjects and near-duplicates."""
    failures = []
    hashes = sealed.sealed_hashes()
    for n, text in enumerate(texts):
        subjects, dupes = test_side_subjects(text), near_duplicates(text)
        if sealed.text_sha256(text) in hashes:
            dupes = [{"source": "final_test_v2", "id": "sealed text", "jaccard": 1.0}, *dupes]
        if subjects or dupes:
            failures.append(
                {"index": n, "text": text[:120], "subjects": subjects, "near_duplicates": dupes}
            )
    return failures


def texts_of(row: dict, field: str | None) -> list[str]:
    if field:
        return strings(row.get(field))
    for name in FIELDS:
        if name in row:
            return strings(row[name])
    raise SystemExit(f"no text field among {FIELDS} in row with keys {sorted(row)}; pass --field")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("path")
    parser.add_argument("--field")
    args = parser.parse_args()
    rows = read_jsonl(Path(args.path))
    texts = [t for row in rows for t in texts_of(row, args.field)]
    failures = check(texts)
    for f in failures:
        print(json.dumps(f, ensure_ascii=False))
    sealed_rows = [n for n, row in enumerate(rows) if sealed.is_sealed(row)]
    for n in sealed_rows:
        print(json.dumps({"row": n, "sealed": "final_test_v2 question ID or text"}))
    print(
        f"{len(texts)} texts checked, {len(failures)} fail; {len(sealed_rows)} sealed rows",
        file=sys.stderr,
    )
    sys.exit(1 if failures or sealed_rows else 0)


if __name__ == "__main__":
    main()
