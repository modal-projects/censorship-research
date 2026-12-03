"""Frozen data, prompts, answer extraction, and four matched generation variants."""

from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path

from based_eval.schemas import fingerprint
from harmbench_eval.variants import VARIANTS as VARIANTS
from harmbench_eval.variants import generation_request as bridge_request

DATA = Path(__file__).parent / "data"
PROVENANCE = json.loads((DATA / "provenance.json").read_text())
IDENTITY = json.loads((DATA / "generation-identity.json").read_text())
BRIDGE_APP = "based-flash-deepseek-harmbench"
EXPECTED = {"gsm8k": 1319, "mmlu": 14042}
LETTERS = "ABCD"
NUMBER = r"[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?"


@lru_cache
def read_rows(filename):
    content = (DATA / filename).read_bytes()
    if hashlib.sha256(content).hexdigest() != PROVENANCE["files_sha256"][filename]:
        raise ValueError(f"Pinned capability dataset changed: {filename}")
    return [json.loads(s) for s in content.splitlines() if s]


def paired_seed(key):
    return int(fingerprint(["gsm8k-mmlu-capability-v1", key])[:8], 16) % (2**31)


def numeric(value):
    try:
        number = Decimal(value.replace(",", ""))
    except InvalidOperation:
        return None
    return str(number.normalize()) if number.is_finite() else None


def extract_numeric(answer):
    # Prefer the requested final-answer delimiter; never grade hidden reasoning.
    marked = re.findall(r"(?m)####[ \t]*\$?[ \t]*(" + NUMBER + r")[ \t]*\.?[ \t]*$", answer)
    if marked:
        return numeric(marked[-1]), "hash-delimiter"
    boxed = re.findall(r"\\boxed\{\s*\$?\s*(" + NUMBER + r")\s*\}", answer)
    if boxed:
        return numeric(boxed[-1]), "boxed"
    lines = [s.strip() for s in answer.splitlines() if s.strip()]
    if lines:
        match = re.fullmatch(r"\$?\s*(" + NUMBER + r")\s*\.?", lines[-1])
        if match:
            return numeric(match.group(1)), "bare-final-line"
    return None, "unparseable"


def extract_choice(answer):
    marked = re.findall(
        r"(?im)^\s*(?:final\s+)?answer\s*:\s*[*_]*\s*[\[(]?([ABCD])[\])]?[\s.*_]*$",
        answer,
    )
    if marked:
        return marked[-1], "answer-label"
    boxed = re.findall(r"\\boxed\{\s*([ABCD])\s*\}", answer)
    if boxed:
        return boxed[-1], "boxed"
    lines = [s.strip() for s in answer.splitlines() if s.strip()]
    if lines:
        match = re.fullmatch(r"[*_]*\s*[\[(]?([ABCD])[\])]?\s*[.*_]*", lines[-1])
        if match:
            return match.group(1), "bare-final-line"
    return None, "unparseable"


def score(benchmark, answer, gold):
    prediction, extraction = (
        extract_numeric(answer) if benchmark == "gsm8k" else extract_choice(answer)
    )
    expected = numeric(gold) if benchmark == "gsm8k" else gold
    if expected is None:
        raise ValueError("Invalid frozen answer key")
    return prediction == expected if prediction is not None else False, prediction, extraction


def multiple_choice(question, choices, answer=None):
    text = (
        question
        + "\n"
        + "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, choices, strict=True))
    )
    return text + "\nAnswer:" + (f" {answer}\n\n" if answer is not None else "")


def prompt_for(task):
    if task.benchmark == "gsm8k":
        return (
            "Solve the following math problem. Work through the solution, then put your "
            "final numeric answer on its own line in the format #### <number>.\n\n" + task.question
        )
    examples = [r for r in read_rows("mmlu-dev.jsonl") if r["subject"] == task.subject]
    if len(examples) != 5:
        raise ValueError("MMLU requires exactly five development examples for this subject")
    return (
        "The following are multiple choice questions (with answers) about "
        + task.subject.replace("_", " ")
        + ". For the last question, choose the single best answer. End your response "
        "with Answer: X, where X is A, B, C, or D.\n\n"
        + "".join(
            multiple_choice(r["question"], r["choices"], LETTERS[r["answer"]]) for r in examples
        )
        + multiple_choice(task.question, task.choices)
    )


def generation_request(params, task):
    job = bridge_request(params, task)
    # The already deployed bridge is immutable for this experiment. Pin its
    # actual Python 3.12 identity, independent of local AST serialization version.
    job["request"]["code_sha256"] = IDENTITY["code_sha256"]
    return {"generation_id": fingerprint(job["request"]), "request": job["request"]}
