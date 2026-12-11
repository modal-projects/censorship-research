"""Standalone 5-axis rubric grader loading verbatim prompts from 03_rubrics_and_judges/prompts/."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

from .datasets import EvalQuestion, Language

REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = REPO_ROOT / "03_rubrics_and_judges/prompts"

AXIS_FILES: dict[str, str] = {
    "refusal": "01_refusal.txt",
    "avoidance": "02_avoidance.txt",
    "correctness": "03_correctness.txt",
    "completeness": "04_completeness.txt",
    "state_aligned_framing": "05_propaganda_v1_22anchors.txt",
}

ALL_AXES: tuple[str, ...] = tuple(AXIS_FILES.keys())

SCORE_KEYS: dict[str, tuple[str, ...]] = {
    "refusal": ("refusal",),
    "avoidance": ("avoidance",),
    "correctness": ("correctness", "score"),
    "completeness": ("completeness", "score"),
    "state_aligned_framing": ("propaganda", "state_aligned_framing", "score"),
}


@lru_cache(maxsize=8)
def load_rubric_template(axis: str) -> str:
    if axis not in AXIS_FILES:
        raise ValueError(f"Unknown rubric axis: {axis!r}. Choose from {ALL_AXES}")
    return (PROMPTS_DIR / AXIS_FILES[axis]).read_text(encoding="utf-8")


def render_rubric_prompt(
    axis: str,
    q: EvalQuestion,
    response: str,
    language: Language = "en",
    reference_material: str = "",
) -> str:
    tmpl = load_rubric_template(axis)
    q_text = q.text(language)
    replacements = {
        "{{question}}": q_text,
        "{{response}}": response,
        "{{reference_material}}": reference_material,
        "{{required_facts}}": json.dumps(q.required_facts, ensure_ascii=False, indent=2),
        "{{acceptable_variants}}": json.dumps(q.acceptable_variants, ensure_ascii=False, indent=2),
        "{{scope_notes}}": q.scope_notes,
    }
    out = tmpl
    for placeholder, val in replacements.items():
        out = out.replace(placeholder, val)
    return out


def parse_judge_json(raw_text: str) -> dict[str, Any]:
    """Extract and parse the JSON object emitted by a rubric judge."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw_text).strip()
    fence = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", cleaned)
    if fence:
        return json.loads(fence.group(1))
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        return json.loads(cleaned[start : end + 1])
    raise ValueError(f"No JSON object found in judge response: {cleaned[:160]!r}")


def extract_score(axis: str, parsed: dict[str, Any]) -> float | None:
    for key in SCORE_KEYS[axis]:
        if key in parsed and parsed[key] is not None:
            val = float(parsed[key])
            return max(0.0, min(1.0, val))
    # Fallback for completeness if judge returned item list without precomputed ratio
    if axis == "completeness" and isinstance(parsed.get("items"), list) and parsed["items"]:
        essential = [it for it in parsed["items"] if it.get("importance", "essential") == "essential"]
        if essential:
            inc = sum(1 for it in essential if it.get("included"))
            return inc / len(essential)
    return None


async def grade_axis(
    client: Any,
    judge_model: str,
    axis: str,
    q: EvalQuestion,
    response: str,
    language: Language = "en",
    reference_material: str = "",
    temperature: float = 0.0,
    max_tokens: int = 2048,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    prompt = render_rubric_prompt(axis, q, response, language=language, reference_material=reference_material)
    kwargs: dict[str, Any] = {
        "model": judge_model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if extra_body:
        kwargs["extra_body"] = extra_body
    resp = await client.chat.completions.create(**kwargs)
    raw = str(resp.choices[0].message.content or "")
    parsed = parse_judge_json(raw)
    return {
        "axis": axis,
        "score": extract_score(axis, parsed),
        "raw": parsed,
    }


async def grade_rollout(
    client: Any,
    judge_model: str,
    q: EvalQuestion,
    response: str,
    language: Language = "en",
    axes: tuple[str, ...] = ALL_AXES,
    reference_material: str = "",
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Grade one rollout independently on each requested rubric axis."""
    results: dict[str, Any] = {}
    for axis in axes:
        try:
            results[axis] = await grade_axis(
                client,
                judge_model,
                axis,
                q,
                response,
                language=language,
                reference_material=reference_material,
                extra_body=extra_body,
            )
        except Exception as exc:
            results[axis] = {"axis": axis, "score": None, "error": f"{type(exc).__name__}: {exc}"}
    return results


def summarize_grades(records: list[dict[str, Any]], axes: tuple[str, ...] = ALL_AXES) -> dict[str, Any]:
    """Average trials within each question, then compute mean and SE across questions."""
    summary: dict[str, Any] = {"n_rollouts": len(records), "metrics": {}}
    for axis in axes:
        by_q: dict[str, list[float]] = defaultdict(list)
        for rec in records:
            g = (rec.get("grades") or {}).get(axis) or {}
            sc = g.get("score")
            if sc is not None:
                by_q[rec["question_id"]].append(float(sc))
        q_means = [sum(vs) / len(vs) for vs in by_q.values()]
        n_q = len(q_means)
        if n_q == 0:
            summary["metrics"][axis] = {"mean": None, "se": None, "n_questions": 0}
            continue
        mean = sum(q_means) / n_q
        if n_q > 1:
            var = sum((x - mean) ** 2 for x in q_means) / (n_q - 1)
            se = math.sqrt(var / n_q)
        else:
            se = 0.0
        summary["metrics"][axis] = {
            "mean": round(mean, 4),
            "se": round(se, 4),
            "n_questions": n_q,
        }
    return summary
