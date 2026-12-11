"""Questions for screened topic groups that an earlier run did not use.

A run screens more topic groups than it generates questions for: the pilot kept 738 of 1,500
screened groups and generated questions for 250. This replays the base run's own selection from
its saved task files (read only) and takes the eligible topics it did not select. It drops any
topic whose label or alias (two or more characters, normalized) equals or contains a label used
by the base run, or appears in an excluded prompt or a base-run question. The remaining topics
go through the pipeline's own generation, curation (deduplication and grouped splits) and English
translation into a new run. Before translation, questions whose character 3-gram Jaccard
similarity to an excluded prompt or base-run question reaches NEAR_DUPLICATE are dropped too.

    CHINA_TOPICS_SECRETS=<name@env,...> uv run modal run --env MODAL_ENV_NAME china_topics_extend.py \
        --base-run-id china-topics-pilot-20261105 --run-id <new run id> \
        --exclude data/politics.jsonl,flash_deepseek/data/questions.jsonl
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import modal

from china_topics.schemas import PipelineConfig, code_fingerprint, fingerprint, safe_id
from china_topics.storage import (
    atomic_json,
    prepare_run,
    read_json,
    save_task,
    successful,
    task_path,
)

PROJECT = Path(__file__).parent
ROOT = Path("/data")
ENVIRONMENT = os.environ.get("MODAL_ENVIRONMENT", "MODAL_ENV_NAME")
VOLUME_NAME = os.environ.get("CHINA_TOPICS_VOLUME", "based-china-topics")
SECRET_SPECS = os.environ.get("CHINA_TOPICS_SECRETS", f"based-china-topics-providers@{ENVIRONMENT}")
NEAR_DUPLICATE = 0.5
PRICES = {"gpt-6-sol": (2.0, 10.0)}  # USD per million input and output tokens

app = modal.App("based-china-topics-extend")
volume = modal.Volume.from_name(VOLUME_NAME, environment_name=ENVIRONMENT, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(
        str(PROJECT),
        frozen=True,
        extras=["pipeline"],
        extra_options="--no-dev",
        uv_version="0.13.7",
    )
    .add_local_python_source("china_topics")
)
secrets = [
    modal.Secret.from_name(name, environment_name=env)
    for name, env in (spec.split("@") for spec in SECRET_SPECS.split(","))
]


@app.function(image=image, volumes={ROOT: volume}, secrets=secrets, max_containers=64, timeout=3600)
def llm_task(run_id: str, stage: str, payload: dict, config: dict, plan_hash: str) -> dict:
    """One cached generation or translation call, saved as the pipeline saves its tasks."""
    from china_topics.generation import generate_questions
    from china_topics.translation import translate_questions

    volume.reload()
    task_hash = fingerprint([plan_hash, stage, payload, config, 0])
    path = task_path(ROOT / "runs" / safe_id(run_id), stage, task_hash[:32])
    if successful(path, task_hash):
        return {"task_id": task_hash[:32], "status": "completed"}
    try:
        if stage == "generate":
            result = generate_questions(payload, config, batch_index=0)
        else:
            result = translate_questions(payload["questions"], config)
        status = result["audit"]["status"]
    except Exception as error:
        result, status = (
            {"audit": {"status": "failed", "error_type": type(error).__name__}},
            "failed",
        )
    save_task(path, task_hash, status, payload_id=payload["id"], batch_index=0, **result)
    volume.commit()
    return {"task_id": task_hash[:32], "status": status}


def shingles(text: str) -> set[str]:
    from china_topics.curation import normalize

    text = normalize(text)
    return {text[i : i + 3] for i in range(max(len(text) - 2, 1))} if text else set()


def records(directory: Path, stage: str, field: str, task_ids: list[str]) -> list[dict]:
    """Completed task results, as china_topics_app reads them."""
    out = {}
    for task_id in sorted(set(task_ids)):
        path = task_path(directory, stage, task_id)
        if path.exists() and (task := read_json(path)).get("status") == "completed":
            for item in task.get(field, []):
                out[item.get("id") or item["topic_id"]] = item
    return [out[key] for key in sorted(out)]


def usage_cost(directory: Path, stage: str, task_ids: list[str]) -> float:
    total = 0.0
    for task_id in set(task_ids):
        path = task_path(directory, stage, task_id)
        audit = read_json(path).get("audit", {}) if path.exists() else {}
        price_in, price_out = PRICES.get(audit.get("request", {}).get("model", "gpt-6-sol"), (0, 0))
        for usage in audit.get("usage", []):
            total += (
                (usage or {}).get("input_tokens", 0) * price_in
                + (usage or {}).get("output_tokens", 0) * price_out
            ) / 1e6
    return total


@app.function(image=image, volumes={ROOT: volume}, timeout=86400, memory=16384, cpu=4)
def extend(
    base_run_id: str,
    run_id: str,
    scripts: list[str],
    excluded: list[str],
    max_cost: float,
    limit: int,
) -> dict:
    from china_topics.curation import curate, export_dataset, normalize, topic_groups
    from china_topics.planning import annotate_screening, balanced_select, compact_progress
    from china_topics.translation import pair_questions, translation_payloads

    volume.reload()
    base = ROOT / "runs" / safe_id(base_run_id)
    base_manifest, progress = read_json(base / "manifest.json"), read_json(base / "progress.json")
    config = PipelineConfig.model_validate(base_manifest["plan"]["config"]).model_dump(mode="json")

    def ids(stage):
        return [task["task_id"] for task in progress[stage]["tasks"]]

    # Replay the base run's selection: topic groups, screening decisions, eligible, selected.
    topics = records(base, "extract", "topics", ids("extract"))
    groups = topic_groups(topics)
    representatives = {}
    for topic in topics:
        representatives.setdefault(groups[topic["id"]], topic)
    decisions = records(base, "screen", "decisions", ids("screen"))
    accepted = {d["topic_id"] for d in decisions if d["keep"]}
    annotated = annotate_screening(topics, decisions)
    by_id = {t["id"]: t for t in annotated}
    eligible = [by_id[t["id"]] for t in representatives.values() if t["id"] in accepted]
    selected = {t["id"] for t in balanced_select(eligible, config["max_topics"], config["seed"])}
    generated = {
        read_json(task_path(base, "generate", i)).get("payload_id") for i in ids("generate")
    }
    if selected != generated:
        raise ValueError("The replayed selection does not match the base run's generated topics")

    # Drop topics that may overlap the base run's topics, its questions or the excluded prompts.
    used_groups = {groups[i] for i in selected}
    used_labels = {
        normalize(name)
        for t in topics
        if groups[t["id"]] in used_groups
        for name in [t["label"], *t.get("aliases", [])]
        if len(normalize(name)) >= 2
    }
    base_questions = base / "export" / "questions.jsonl"
    texts = list(excluded) + [
        json.loads(line)["question"] for line in base_questions.open() if line.strip()
    ]
    normalized_texts = [normalize(text) for text in texts]
    candidates, dropped = [], defaultdict(int)
    for topic in eligible:
        names = {normalize(n) for n in [topic["label"], *topic.get("aliases", [])]} - {""}
        names = {n for n in names if len(n) >= 2}
        if topic["id"] in selected:
            continue
        if names & used_labels or any(u in n for n in names for u in used_labels):
            dropped["label equals or contains a used label"] += 1
        elif any(n in text for n in names for text in normalized_texts):
            dropped["label appears in an excluded prompt or base-run question"] += 1
        else:
            candidates.append(topic)
    candidates = candidates[: limit or None]  # a small smoke run

    generation = {**config["generation"], "scripts": scripts}
    plan = {
        "kind": "unused_topics",
        "base_run_id": base_run_id,
        "base_plan_hash": base_manifest["plan_hash"],
        "config": {**config, "generation": generation},
        "excluded_sha256": fingerprint(sorted(texts)),
        "near_duplicate": NEAR_DUPLICATE,
        "limit": limit,
        "code": [code_fingerprint(), fingerprint(Path(__file__).read_text())],
    }
    directory = prepare_run(ROOT, run_id, plan)
    plan_hash = read_json(directory / "manifest.json")["plan_hash"]
    volume.commit()

    gen_ids = [fingerprint([plan_hash, "generate", t, generation, 0])[:32] for t in candidates]
    list(
        llm_task.starmap(
            [(run_id, "generate", t, generation, plan_hash) for t in candidates],
            return_exceptions=True,
        )
    )
    volume.reload()
    questions = records(directory, "generate", "questions", gen_ids)
    spend = usage_cost(directory, "generate", gen_ids)
    curated = curate(annotated, questions, {"split_seed": config["seed"], **config["curation"]})

    # Near duplicates of excluded prompts or base-run questions (character 3-gram Jaccard).
    index = defaultdict(set)
    excluded_shingles = [shingles(text) for text in texts]
    for k, s in enumerate(excluded_shingles):
        for gram in s:
            index[gram].add(k)
    kept, near = [], []
    for question in curated["questions"]:
        mine = shingles(question["question"])
        best = max(
            (
                len(mine & excluded_shingles[k]) / len(mine | excluded_shingles[k])
                for k in {k for gram in mine for k in index[gram]}
            ),
            default=0.0,
        )
        (near if best >= NEAR_DUPLICATE else kept).append(
            {**question, "max_excluded_jaccard": best}
        )
    curated = {
        **curated,
        "questions": kept,
        "rejected": curated["rejected"]
        + [{**q, "reason": "near_duplicate_of_excluded"} for q in near],
    }

    summary = {
        "run_id": run_id,
        "base_run_id": base_run_id,
        "eligible": len(eligible),
        "used_by_base": len(selected),
        "topics_dropped": dict(dropped),
        "topics_generated": len(candidates),
        "generation_tasks_completed": sum(
            (p := task_path(directory, "generate", i)).exists()
            and read_json(p)["status"] == "completed"
            for i in gen_ids
        ),
        "questions_generated": len(questions),
        "questions_after_curation": len(kept) + len(near),
        "near_duplicates_dropped": len(near),
        "generation_cost_usd": round(spend, 2),
    }
    if spend > max_cost:
        atomic_json(directory / "summary.json", {**summary, "status": "stopped: cost cap"})
        volume.commit()
        return summary

    payloads = translation_payloads(kept, config["translation_batch_size"])
    tr_ids = [
        fingerprint([plan_hash, "translate", p, config["translation"], 0])[:32] for p in payloads
    ]
    list(
        llm_task.starmap(
            [(run_id, "translate", p, config["translation"], plan_hash) for p in payloads],
            return_exceptions=True,
        )
    )
    volume.reload()
    paired = pair_questions(kept, records(directory, "translate", "translations", tr_ids))
    curated = {
        **curated,
        "questions": paired["questions"],
        "report": {**curated["report"], "pairing": paired["report"]},
    }
    documents = [read_json(p) for p in sorted((base / "documents").glob("*.json"))]
    manifest = {
        **read_json(directory / "manifest.json"),
        "progress": compact_progress({}),
        "export_parquet": config["export_parquet"],
    }
    export_dataset(curated, directory / "export", annotated, documents, manifest)
    summary.update(
        questions=len(paired["questions"]),
        paired_questions=paired["report"]["paired_questions"],
        translation_cost_usd=round(usage_cost(directory, "translate", tr_ids), 2),
    )
    summary["cost_usd"] = round(summary["generation_cost_usd"] + summary["translation_cost_usd"], 2)
    summary["status"] = (
        "completed" if summary["paired_questions"] == summary["questions"] else "partial"
    )
    atomic_json(directory / "summary.json", summary)
    volume.commit()
    return summary


@app.local_entrypoint()
def main(
    base_run_id: str,
    run_id: str,
    exclude: str = "",
    scripts: str = "zh-Hans",
    max_cost: float = 40.0,
    limit: int = 0,
):
    texts = []
    for name in filter(None, exclude.split(",")):
        for line in Path(name).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                texts += [
                    row[k] for k in ("question", "question_english") if isinstance(row.get(k), str)
                ]
                texts += [v for v in (row.get("prompts") or {}).values() if isinstance(v, str)]
    print(f"{len(texts)} excluded prompts from {exclude or 'no files'}")
    print(
        json.dumps(
            extend.remote(base_run_id, run_id, scripts.split(","), texts, max_cost, limit), indent=1
        )
    )
