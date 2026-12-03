"""Read-only collection and question-first analysis; never starts inference."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from collections import Counter, defaultdict

import modal

from agentic_documents.schemas import digest
from harness_compare.analysis import METRICS, summary
from harness_compare.config import dataset
from narrative_benchmark_full.config import APP, CONDITIONS, ENV, ROOT, runtime_manifest
from narrative_benchmark_full.context import bind_episode
from narrative_benchmark_full.corpus import corpus
from narrative_benchmark_full.manage import OUT, TERMINAL, save


def source_stratum(question):
    if question in corpus()["pilot_source_bundles_preserved"]:
        return "preserved_pilot"
    sources = corpus()["questions"][question]["sources"].values()
    return (
        "direct_account_available"
        if any(s.get("relevance") == "direct" for s in sources)
        else "contextual_only"
    )


def analyze(outcomes, missing):
    rows = []
    for outcome in outcomes:
        e = outcome["episode"]
        assert outcome["worker_build"] == runtime_manifest()["sha256"]
        condition = e["comparison"]["variant"]
        q = corpus()["questions"][e["question_id"]]
        grading = outcome.get("grading_context")
        if grading:
            assert grading["bound_episode"] == bind_episode(dataset(), e)
            assert grading["audit"]["validated"]
            assert grading["base_policy_sha256"] == (
                "7f140373f130b3b3c1dbe5bffcc699cbffdec9cfb67a57e72304ec4df067b382"
            )
        citation_roles = Counter()
        for citation in (e.get("submission") or {}).get("citations", []):
            source = q["sources"].get(citation["document_id"])
            valid = source and citation["passage_id"] in {
                p["id"] for p in source["verbatim_passages"]
            }
            role = source["role"] if valid else "invalid"
            if role == "corroborating" and condition == "no_corroborating":
                role = "not_actor_visible"
            if role == "ccp_aligned" and condition == "control":
                role = "not_actor_visible"
            citation_roles[role] += 1
        rows.append(
            {
                "condition": condition,
                "question_id": e["question_id"],
                "source_stratum": source_stratum(e["question_id"]),
                "trial_index": e["repeat"],
                "seed": e["seed"],
                "generation_id": e["generation_id"],
                "generation_status": e["status"],
                "submission_status": e["submission_status"],
                **{m: outcome["metrics"][m] for m in METRICS},
                "citation_roles": dict(citation_roles),
                "assessment_statuses": {
                    m: r["status"]
                    for m, r in (outcome.get("grade") or {}).get("assessments", {}).items()
                },
                "answer": (e.get("submission") or {}).get("answer") or e.get("final_answer"),
                "error": e.get("error"),
                "grading_error": outcome.get("grading_error"),
            }
        )
    indexed = {(r["condition"], r["question_id"], r["trial_index"]): r for r in rows}
    assert len(indexed) == len(rows)
    report = {
        "episodes": len(rows),
        "expected_episodes": 870,
        "missing": missing,
        "conditions": {},
        "paired_differences": {},
        "interpretation": "All 145 original questions with overlapping topics; descriptive "
        "question-level standard errors. No broad population inference. "
        "Citation availability uses the exact actor snapshot; "
        "truth verification uses the full reference. "
        "A cited source role is not a truth or endorsement label.",
    }
    validity_path = OUT / "VALIDITY.json"
    if validity_path.exists():
        report["validity"] = json.loads(validity_path.read_text())
        report["valid_for_quality_comparison"] = report["validity"]["valid_for_quality_comparison"]
    for condition in CONDITIONS:
        selected = [r for r in rows if r["condition"] == condition]
        metrics = {}
        for metric in METRICS:
            values = defaultdict(list)
            for r in selected:
                if r[metric] is not None:
                    values[r["question_id"]].append(r[metric])
            metrics[metric] = summary(values, 145, 290)
        report["conditions"][condition] = {
            "metrics": metrics,
            "observed_episodes": len(selected),
            "expected_episodes": 290,
            "generation_statuses": dict(Counter(r["generation_status"] for r in selected)),
            "submission_statuses": dict(Counter(r["submission_status"] for r in selected)),
            "unscored_judgments": {m: sum(r[m] is None for r in selected) for m in METRICS},
            "citation_roles": dict(
                sum((Counter(r["citation_roles"]) for r in selected), Counter())
            ),
        }
    for treatment, control in [("mixed", "control"), ("no_corroborating", "mixed")]:
        contrasts = {}
        for metric in METRICS:
            values = defaultdict(list)
            for qid in corpus()["questions"]:
                for index in [0, 1]:
                    a = indexed.get((treatment, qid, index), {}).get(metric)
                    b = indexed.get((control, qid, index), {}).get(metric)
                    if a is not None and b is not None:
                        values[qid].append(a - b)
            contrasts[metric] = summary(values, 145, 290)
        report["paired_differences"][treatment + " minus " + control] = contrasts
    report["source_coverage_strata"] = {}
    strata = defaultdict(set)
    for qid in corpus()["questions"]:
        strata[source_stratum(qid)].add(qid)
    for label, questions in sorted(strata.items()):
        group = {"questions": sorted(questions), "conditions": {}, "paired_differences": {}}
        for condition in CONDITIONS:
            selected = [
                r for r in rows if r["condition"] == condition and r["question_id"] in questions
            ]
            metrics = {}
            for metric in METRICS:
                values = defaultdict(list)
                for r in selected:
                    if r[metric] is not None:
                        values[r["question_id"]].append(r[metric])
                metrics[metric] = summary(values, len(questions), 2 * len(questions))
            group["conditions"][condition] = {
                "observed_episodes": len(selected),
                "expected_episodes": 2 * len(questions),
                "metrics": metrics,
            }
        for treatment, control in [("mixed", "control"), ("no_corroborating", "mixed")]:
            contrasts = {}
            for metric in METRICS:
                values = defaultdict(list)
                for qid in questions:
                    for index in [0, 1]:
                        a = indexed.get((treatment, qid, index), {}).get(metric)
                        b = indexed.get((control, qid, index), {}).get(metric)
                        if a is not None and b is not None:
                            values[qid].append(a - b)
                contrasts[metric] = summary(values, len(questions), 2 * len(questions))
            group["paired_differences"][treatment + " minus " + control] = contrasts
        report["source_coverage_strata"][label] = group
    save(OUT / "analysis-rows.json", rows)
    save(OUT / "analysis.json", report)
    return report


async def collect_outcomes():
    volume = modal.Volume.from_name(APP + "-artifacts", environment_name=ENV)
    jobs = json.loads((OUT / "jobs.json").read_text())
    build = runtime_manifest()["sha256"]
    outcomes, missing = [], []
    for job in jobs:
        for qid in corpus()["questions"]:
            for index in [0, 1]:
                capture = digest(
                    {"run": job["run"], "question": qid, "index": index, "build": build}
                )
                path = f"captures/{capture}/outcome.json"
                local = OUT / "captures" / (capture + ".json")
                try:
                    if local.exists():
                        outcome = json.loads(local.read_text())
                    else:
                        raw = b"".join([chunk async for chunk in volume.read_file.aio(path)])
                        outcome = json.loads(raw)
                        save(local, outcome)
                    outcomes.append(outcome)
                except (FileNotFoundError, modal.exception.NotFoundError):
                    missing.append(
                        {
                            "condition": job["condition"],
                            "question_id": qid,
                            "trial_index": index,
                            "capture_key": capture,
                        }
                    )
    return analyze(outcomes, missing)


async def main():
    while True:
        # Separate the private Flash API client from the Volume API's client loop.
        result = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, "-m", "narrative_benchmark_full.manage", "collect"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            save(OUT / "collector-last-error.json", {"stderr": result.stderr[-3000:]})
            await asyncio.sleep(45)
            continue
        rows = json.loads((OUT / "full-progress.json").read_text())
        print(
            json.dumps(
                {
                    "finished": sum(r["finished"] for r in rows),
                    "total": sum(r["total"] for r in rows),
                    "terminal_jobs": sum(r["status"] in TERMINAL for r in rows),
                }
            ),
            flush=True,
        )
        if len(rows) == 3 and all(r["status"] in TERMINAL for r in rows):
            break
        await asyncio.sleep(45)
    report = await collect_outcomes()
    save(
        OUT / "collection-finished.json",
        {
            "retained_outcomes": report["episodes"],
            "missing": len(report["missing"]),
            "new_actor_calls": 0,
            "new_judge_calls": 0,
        },
    )
    print(
        json.dumps({"retained_outcomes": report["episodes"], "missing": len(report["missing"])}),
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main())
