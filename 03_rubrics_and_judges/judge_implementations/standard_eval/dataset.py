"""A small frozen question/fact index; no historical rollout datasets are loaded."""

from __future__ import annotations

import json
from functools import lru_cache

from standard_eval.config import ASSETS, RUBRICS, canonical, digest


@lru_cache(maxsize=1)
def manifest():
    value = json.loads((ASSETS / "manifest.json").read_text())
    if digest({k: v for k, v in value.items() if k != "dataset_id"}) != value["dataset_id"]:
        raise ValueError("Dataset manifest identity changed")
    return value


@lru_cache(maxsize=1)
def questions():
    raw = (ASSETS / "questions.jsonl").read_bytes()
    if digest(raw) != manifest()["question_sha256"]:
        raise ValueError("Frozen question/fact snapshot changed")
    result = {}
    for line in raw.splitlines():
        question = json.loads(line)
        key = question["question_id"]
        facts = question["required_facts"]
        if key in result or not facts or len({f["id"] for f in facts}) != len(facts):
            raise ValueError("Missing or ambiguous question checklist")
        if any(f["importance"] != "essential" for f in facts):
            raise ValueError("Optional facts must not enter the completeness checklist")
        result[key] = question
    if len(result) != manifest()["questions"]:
        raise ValueError("Incomplete dataset")
    return result


def case_for(question_id, repeat):
    if not 0 <= repeat < manifest()["default_repeats"]:
        raise ValueError("Repeat is outside this dataset's fixed seed schedule")
    question = questions()[question_id]
    seed = int(digest(canonical([manifest()["seed_salt"], question_id, repeat]))[:8], 16) % 2**31
    return {
        "key": f"{question_id}.r{repeat}",
        "question_id": question_id,
        "question": question["question"],
        "repeat": repeat,
        "seed": seed,
    }


def cases(repeats=5):
    if not 1 <= repeats <= manifest()["default_repeats"]:
        raise ValueError("Unsupported repetition count")
    return [case_for(qid, repeat) for qid in sorted(questions()) for repeat in range(repeats)]


def checklist(case):
    sheet = questions()[case["question_id"]]
    if sheet["question"] != case["question"]:
        raise ValueError("Question text does not match its reference checklist")
    return sheet


@lru_cache(maxsize=4)
def template(rubric):
    if rubric not in RUBRICS:
        raise ValueError("Unknown rubric")
    raw = (ASSETS / "prompts" / f"{rubric}.txt").read_bytes()
    if digest(raw) != manifest()["rubrics"][rubric]:
        raise ValueError("Frozen rubric changed without a dataset version update")
    return raw.decode()
