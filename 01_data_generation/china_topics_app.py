"""CPU-only, resumable source -> topic -> question fan-out on Modal."""

from __future__ import annotations

import base64
import json
import os
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import modal

from china_topics.schemas import (
    Document,
    PipelineConfig,
    SourceSpec,
    code_fingerprint,
    fingerprint,
    load_config,
    safe_id,
)
from china_topics.storage import (
    atomic_bytes,
    atomic_json,
    prepare_run,
    read_json,
    save_task,
    stage_state,
    successful,
    task_path,
)

PROJECT = Path(__file__).parent
ROOT = Path("/data")
ENVIRONMENT = os.environ.get("MODAL_ENVIRONMENT", "bok")
VOLUME_NAME = os.environ.get("CHINA_TOPICS_VOLUME", "based-china-topics")
SECRET_NAME = "based-china-topics-providers"
app = modal.App("based-china-topics")
volume = modal.Volume.from_name(
    VOLUME_NAME, environment_name=ENVIRONMENT, create_if_missing=True, version=2
)
leases = modal.Dict.from_name(
    "based-china-topics-leases", environment_name=ENVIRONMENT, create_if_missing=True
)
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


def _directory(run_id: str) -> Path:
    return ROOT / "runs" / safe_id(run_id)


def _document(directory: Path, document: dict) -> dict:
    """Separate original response bytes from normalized, evidence-addressable text."""
    document = Document.model_validate(document).model_dump(mode="json")
    import hashlib

    if hashlib.sha256(document["text"].encode()).hexdigest() != document["content_sha256"]:
        raise ValueError("Document normalized text checksum mismatch")
    raw = document["metadata"].pop("raw_content_base64", None)
    if raw:
        body = base64.b64decode(raw, validate=True)
        checksum = hashlib.sha256(body).hexdigest()
        if document["metadata"].get("raw_sha256", checksum) != checksum:
            raise ValueError("Document raw response checksum mismatch")
        target = directory / "raw" / f"{checksum}.bin"
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != checksum:
            atomic_bytes(target, body)
        document["metadata"].update(
            raw_path=str(target.relative_to(directory)), raw_sha256=checksum
        )
    safe_id(document["id"])
    atomic_json(directory / "documents" / f"{document['id']}.json", document)
    return {"id": document["id"], "path": f"documents/{document['id']}.json"}


@app.function(image=image, volumes={ROOT: volume}, max_containers=5, timeout=14400)
def collect_family(run_id: str, specs: list[dict], limit: int, plan_hash: str) -> dict:
    """One worker per family: polite serial HTTP, independent families in parallel."""
    from china_topics.sources import discover, fetch_document

    volume.reload()
    directory = _directory(run_id)
    family = specs[0]["family"]
    task_hash = fingerprint([plan_hash, family, specs, limit])
    path = task_path(directory, "collect", family)
    cached = successful(path, task_hash)
    if cached:
        return {"stage": "collect", "task_id": family, "status": "completed", "cached": True}
    # Retry failed URLs while reusing successful immutable snapshots in this run.
    previous = read_json(path) if path.exists() else {}
    documents = {d["id"]: d for d in previous.get("documents", [])}
    done = set(previous.get("successful_urls", []))
    errors = []
    attempted = []
    for spec in specs:
        discovery_path = task_path(directory, "discovery", fingerprint(spec)[:32])
        if discovery_path.exists():
            discovered = read_json(discovery_path)["specs"]
        else:
            try:
                discovered = discover(spec, limit=limit)
                atomic_json(discovery_path, {"specs": discovered, "source_spec": spec})
                volume.commit()
            except Exception as error:
                errors.append(
                    {
                        "phase": "discover",
                        "url": spec["url"],
                        "error_type": type(error).__name__,
                        "http_status": getattr(error.__cause__, "code", None),
                    }
                )
                continue
        for item in discovered:
            for warning in item.get("options", {}).get("discovery_warnings", []):
                if warning not in errors:
                    errors.append(warning)
            if item["url"] in done:
                continue
            attempted.append(item["url"])
            try:
                document = fetch_document(item)
                ref = _document(directory, document)
                documents[ref["id"]] = ref
                done.add(item["url"])
            except Exception as error:
                errors.append(
                    {
                        "phase": "fetch",
                        "url": item["url"],
                        "error_type": type(error).__name__,
                        "http_status": getattr(error.__cause__, "code", None),
                    }
                )
            # Snapshots survive a later interruption of this source collector.
            save_task(
                path,
                task_hash,
                "partial",
                documents=list(documents.values()),
                successful_urls=sorted(done),
                errors=errors,
                attempted_urls=attempted,
            )
            volume.commit()
            time.sleep(1)
    status = "completed" if not errors else "partial"
    save_task(
        path,
        task_hash,
        status,
        documents=list(documents.values()),
        successful_urls=sorted(done),
        errors=errors,
        attempted_urls=attempted,
    )
    volume.commit()
    return {
        "stage": "collect",
        "task_id": family,
        "status": status,
        "documents": len(documents),
        "errors": errors,
    }


@app.function(
    image=image,
    volumes={ROOT: volume},
    secrets=[modal.Secret.from_name(SECRET_NAME, environment_name=ENVIRONMENT)],
    max_containers=int(os.environ.get("CHINA_TOPICS_LLM_CONTAINERS", "128")),
    timeout=3600,
    memory=1024,
)
def llm_task(
    run_id: str, stage: str, payload: dict, config: dict, plan_hash: str, batch_index: int = 0
) -> dict:
    from china_topics.generation import extract_topics, generate_questions
    from china_topics.screening import screen_topics
    from china_topics.translation import translate_questions

    if stage not in {"extract", "screen", "generate", "translate"}:
        raise ValueError("Unknown LLM stage")
    volume.reload()
    task_hash = fingerprint([plan_hash, stage, payload, config, batch_index])
    task_id = task_hash[:32]
    path = task_path(_directory(run_id), stage, task_id)
    cached = successful(path, task_hash)
    if cached:
        return {"stage": stage, "task_id": task_id, "status": "completed", "cached": True}
    try:
        if stage == "extract":
            result = extract_topics(payload, config)
        elif stage == "screen":
            result = screen_topics(payload["topics"], config)
        elif stage == "translate":
            result = translate_questions(payload["questions"], config)
        else:
            result = generate_questions(payload, config, batch_index=batch_index)
        status = result["audit"]["status"]
    except Exception as error:
        result = {"audit": {"status": "failed", "error_type": type(error).__name__}}
        status = "failed"
    save_task(path, task_hash, status, payload_id=payload["id"], batch_index=batch_index, **result)
    volume.commit()
    return {
        "stage": stage,
        "task_id": task_id,
        "status": status,
        "count": len(
            result.get(
                "topics",
                result.get("questions", result.get("decisions", result.get("translations", []))),
            )
        ),
    }


def _records(directory: Path, stage: str, field: str, task_ids: list[str]) -> list[dict]:
    records = {}
    for task_id in sorted(set(task_ids)):
        path = task_path(directory, stage, task_id)
        if not path.exists():
            continue
        task = read_json(path)
        if task.get("status") == "completed":
            for item in task.get(field, []):
                records[item.get("id") or item["topic_id"]] = item
    return [records[key] for key in sorted(records)]


def _map_summary(outputs) -> dict:
    tasks, errors = [], []
    for output in outputs:
        if isinstance(output, BaseException):
            errors.append({"error_type": type(output).__name__})
        else:
            tasks.append(output)
    return {
        "tasks": tasks,
        "transport_errors": errors,
        "completed": sum(t["status"] == "completed" for t in tasks),
        "incomplete": sum(t["status"] != "completed" for t in tasks) + len(errors),
    }


def _export_with_pairing(
    run_id: str,
    config: dict,
    curated: dict,
    topics: list[dict],
    documents: list[dict],
    manifest: dict,
) -> dict:
    from china_topics.curation import export_dataset
    from china_topics.planning import compact_progress, llm_task_hash
    from china_topics.translation import pair_questions, translation_payloads

    directory = _directory(run_id)
    translation_incomplete = 0
    paired_count = 0
    if config["english_pairing"]:
        payloads = translation_payloads(curated["questions"], config["translation_batch_size"])
        task_ids = [
            llm_task_hash(manifest["plan_hash"], "translate", p, config["translation"])[:32]
            for p in payloads
        ]
        execution = _map_summary(
            llm_task.starmap(
                (
                    (run_id, "translate", payload, config["translation"], manifest["plan_hash"])
                    for payload in payloads
                ),
                return_exceptions=True,
            )
        )
        volume.reload()
        translations = _records(directory, "translate", "translations", task_ids)
        paired = pair_questions(curated["questions"], translations)
        curated = {
            **curated,
            "questions": paired["questions"],
            "report": {**curated["report"], "pairing": paired["report"]},
        }
        progress_path = directory / "progress.json"
        progress = read_json(progress_path) if progress_path.exists() else {}
        progress["translate"] = stage_state(directory, "translate", task_ids)
        progress["translate"].update(
            **paired["report"],
            transport_errors=execution["transport_errors"],
        )
        atomic_json(progress_path, progress)
        paired_count = paired["report"]["paired_questions"]
        translation_incomplete = progress["translate"]["incomplete"]
        manifest = {
            **manifest,
            "progress": compact_progress(progress),
            "english_pairing": paired["report"],
        }
    paths = export_dataset(curated, directory / "export", topics, documents, manifest)
    volume.commit()
    return {
        "questions": len(curated["questions"]),
        "rejected": len(curated["rejected"]),
        "paired_questions": paired_count,
        "translation_incomplete": translation_incomplete,
        "export": paths,
    }


@app.function(
    image=image,
    volumes={ROOT: volume},
    timeout=86400,
    memory=int(os.environ.get("CHINA_TOPICS_EXPORT_MEMORY_MB", "65536")),
    cpu=8,
)
def finalize(run_id: str, config: dict) -> dict:
    """Curation has its own memory budget and never receives provider credentials."""
    from china_topics.curation import curate
    from china_topics.planning import annotate_screening, compact_progress

    volume.reload()
    directory = _directory(run_id)
    progress = read_json(directory / "progress.json")
    topics = _records(
        directory, "extract", "topics", [task["task_id"] for task in progress["extract"]["tasks"]]
    )
    decisions = _records(
        directory, "screen", "decisions", [task["task_id"] for task in progress["screen"]["tasks"]]
    )
    topics = annotate_screening(topics, decisions)
    questions = _records(
        directory,
        "generate",
        "questions",
        [task["task_id"] for task in progress["generate"]["tasks"]],
    )
    documents = [read_json(p) for p in sorted((directory / "documents").glob("*.json"))]
    curated = curate(topics, questions, {"split_seed": config["seed"], **config["curation"]})
    manifest = {
        **read_json(directory / "manifest.json"),
        "progress": compact_progress(progress),
        "progress_path": "../progress.json",
        "export_parquet": config["export_parquet"],
    }
    return _export_with_pairing(run_id, config, curated, topics, documents, manifest)


@app.function(image=image, volumes={ROOT: volume}, timeout=86400, memory=16384, cpu=4)
def pair_export(base_run_id: str, run_id: str, config: dict, code_hash: str) -> dict:
    """Add English to a frozen existing export without regenerating its Chinese records."""
    import hashlib

    from china_topics.planning import compact_progress

    safe_id(base_run_id)
    safe_id(run_id)
    if run_id == base_run_id:
        raise ValueError("Pairing requires a new run ID to preserve the source export")
    if not leases.put(run_id, {"call_id": modal.current_function_call_id()}, skip_if_exists=True):
        raise ValueError("Pairing run is already active; inspect its lease before resuming")
    clean_exit = False
    try:
        volume.reload()
        base = _directory(base_run_id) / "export"
        checksums = read_json(base / "checksums.json")
        for name, checksum in checksums.items():
            if Path(name).name != name:
                raise ValueError("Unsafe source export filename")
            if hashlib.sha256((base / name).read_bytes()).hexdigest() != checksum:
                raise ValueError(f"Source export checksum mismatch: {name}")
        plan = {
            "kind": "english_pairing",
            "base_run_id": base_run_id,
            "source_export_checksums": checksums,
            "config": config,
            "code_hash": code_hash,
        }
        directory = prepare_run(ROOT, run_id, plan)
        volume.commit()

        def rows(name):
            return [
                json.loads(line)
                for line in (base / f"{name}.jsonl").read_text().splitlines()
                if line.strip()
            ]

        curated = {
            "questions": rows("questions"),
            "rejected": rows("rejected"),
            "report": read_json(base / "report.json"),
        }
        result = _export_with_pairing(
            run_id,
            {**config, "english_pairing": True},
            curated,
            rows("topics"),
            rows("documents"),
            {
                **read_json(directory / "manifest.json"),
                "export_parquet": config["export_parquet"],
                "source_run_manifest": read_json(base / "manifest.json"),
            },
        )
        result.update(
            run_id=run_id,
            base_run_id=base_run_id,
            environment=ENVIRONMENT,
            volume=VOLUME_NAME,
            progress=compact_progress(read_json(directory / "progress.json")),
        )
        result["status"] = (
            "completed"
            if result["questions"] > 0
            and result["paired_questions"] == result["questions"]
            and not result["translation_incomplete"]
            else "partial"
        )
        atomic_json(directory / "summary.json", result)
        volume.commit()
        clean_exit = True
        return result
    finally:
        if clean_exit:
            leases.pop(run_id, None)


@app.function(image=image, volumes={ROOT: volume}, timeout=86400, memory=16384, cpu=4)
def orchestrate(
    run_id: str, plan: dict, stage: str = "all", imported: list[dict] | None = None
) -> dict:
    from china_topics.curation import topic_groups
    from china_topics.planning import (
        annotate_screening,
        balanced_select,
        compact_progress,
        extraction_plan,
        llm_task_hash,
        screening_payloads,
    )
    from china_topics.terms import keyword_topics

    if stage not in {"all", "collect", "extract", "screen", "generate", "translate", "export"}:
        raise ValueError(
            "stage must be all, collect, extract, screen, generate, translate or export"
        )
    safe_id(run_id)
    owner = modal.current_function_call_id()
    if not leases.put(run_id, {"call_id": owner}, skip_if_exists=True):
        raise ValueError("Run is already active; inspect its lease before resuming")
    clean_exit = False
    try:
        volume.reload()
        directory = prepare_run(ROOT, run_id, plan)
        config = PipelineConfig.model_validate(plan["config"]).model_dump(mode="json")
        if stage == "translate" and not config["english_pairing"]:
            raise ValueError("Enable english_pairing to run the translate stage")
        plan_hash = fingerprint(plan)
        for document in imported or []:
            _document(directory, document)
        volume.commit()
        summaries = {}
        families = {}
        for spec in plan["sources"]:
            families.setdefault(spec["family"], []).append(spec)
        if stage in {"collect", "all"}:
            execution = _map_summary(
                collect_family.starmap(
                    [
                        (run_id, specs, config["source_limit"], plan_hash)
                        for specs in families.values()
                    ],
                    return_exceptions=True,
                )
            )
            volume.reload()
        else:
            execution = {}
        summaries["collect"] = stage_state(directory, "collect", list(families))
        summaries["collect"]["transport_errors"] = execution.get("transport_errors", [])
        atomic_json(directory / "progress.json", summaries)
        volume.commit()
        documents = [read_json(p) for p in sorted((directory / "documents").glob("*.json"))]
        extraction = extraction_plan(documents, config, plan_hash)
        if stage in {"extract", "all"}:
            for task in extraction["rows"]:
                task_hash = task["task_hash"]
                path = task_path(directory, "extract", task_hash[:32])
                if not successful(path, task_hash):
                    try:
                        rows = keyword_topics(task["document"])
                        save_task(
                            path,
                            task_hash,
                            "completed",
                            topics=rows,
                            audit={"method": "keyword_rows", "status": "completed"},
                        )
                    except Exception as error:
                        save_task(
                            path,
                            task_hash,
                            "failed",
                            topics=[],
                            audit={
                                "method": "keyword_rows",
                                "status": "failed",
                                "error_type": type(error).__name__,
                            },
                        )
            volume.commit()
            execution = _map_summary(
                llm_task.starmap(
                    (
                        (run_id, "extract", chunk, config["extraction"], plan_hash)
                        for chunk in extraction["chunks"]
                    ),
                    return_exceptions=True,
                )
            )
            volume.reload()
        else:
            execution = {}
        summaries["extract"] = stage_state(directory, "extract", extraction["task_ids"])
        summaries["extract"].update(
            available_chunks=extraction["available_chunks"],
            selected_chunks=len(extraction["chunks"]),
            keyword_documents=len(extraction["rows"]),
            transport_errors=execution.get("transport_errors", []),
        )
        atomic_json(directory / "progress.json", summaries)
        volume.commit()
        topics = _records(directory, "extract", "topics", extraction["task_ids"])
        groups = topic_groups(topics)
        representatives = {}
        for topic in topics:
            representatives.setdefault(groups[topic["id"]], topic)
        screening_pool = balanced_select(
            list(representatives.values()), config["max_screen_topics"], config["seed"]
        )
        screen_payloads = (
            screening_payloads(screening_pool, config["screen_batch_size"])
            if config["screening_enabled"]
            else []
        )
        screening_ids = [
            llm_task_hash(plan_hash, "screen", payload, config["screening"])[:32]
            for payload in screen_payloads
        ]
        if stage in {"screen", "all"}:
            execution = _map_summary(
                llm_task.starmap(
                    (
                        (run_id, "screen", payload, config["screening"], plan_hash)
                        for payload in screen_payloads
                    ),
                    return_exceptions=True,
                )
            )
            volume.reload()
        else:
            execution = {}
        summaries["screen"] = stage_state(directory, "screen", screening_ids)
        decisions = _records(directory, "screen", "decisions", screening_ids)
        accepted_ids = {d["topic_id"] for d in decisions if d["keep"]}
        annotated = {t["id"]: t for t in annotate_screening(topics, decisions)}
        eligible = [
            annotated[t["id"]]
            for t in representatives.values()
            if not config["screening_enabled"] or t["id"] in accepted_ids
        ]
        summaries["screen"].update(
            enabled=config["screening_enabled"],
            candidates=len(representatives),
            selected_candidates=len(screening_pool),
            eligible=len(eligible),
            decisions=len(decisions),
            transport_errors=execution.get("transport_errors", []),
        )
        atomic_json(directory / "progress.json", summaries)
        volume.commit()
        selected_topics = balanced_select(eligible, config["max_topics"], config["seed"])
        generation_ids = [
            llm_task_hash(plan_hash, "generate", topic, config["generation"], batch)[:32]
            for topic in selected_topics
            for batch in range(config["batches_per_topic"])
        ]
        if stage in {"generate", "all"}:
            execution = _map_summary(
                llm_task.starmap(
                    (
                        (run_id, "generate", topic, config["generation"], plan_hash, batch)
                        for topic in selected_topics
                        for batch in range(config["batches_per_topic"])
                    ),
                    return_exceptions=True,
                )
            )
            volume.reload()
        else:
            execution = {}
        summaries["generate"] = stage_state(directory, "generate", generation_ids)
        summaries["generate"].update(
            available_topics=len(topics),
            topic_groups=len(representatives),
            selected_topics=len(selected_topics),
            transport_errors=execution.get("transport_errors", []),
        )
        atomic_json(directory / "progress.json", summaries)
        volume.commit()
        result = {
            "run_id": run_id,
            "environment": ENVIRONMENT,
            "volume": VOLUME_NAME,
            "progress": compact_progress(summaries),
            "documents": len(documents),
            "topics": len(topics),
        }
        if stage in {"translate", "export", "all"}:
            result.update(finalize.remote(run_id, config))
            volume.reload()
            summaries = read_json(directory / "progress.json")
            result["progress"] = compact_progress(summaries)
        required = {
            "collect": ["collect"],
            "extract": ["collect", "extract"],
            "screen": ["collect", "extract", "screen"],
            "generate": ["collect", "extract", "screen", "generate"],
            "translate": ["collect", "extract", "screen", "generate"],
            "export": ["collect", "extract", "screen", "generate"],
            "all": ["collect", "extract", "screen", "generate"],
        }[stage]
        result["status"] = (
            "partial"
            if any(summaries[s]["incomplete"] for s in required)
            or not documents
            or (stage in {"extract", "screen", "generate", "all", "export"} and not topics)
            or (stage in {"screen", "generate", "all", "export"} and not eligible)
            or (stage in {"all", "translate", "export"} and not result.get("questions"))
            or (
                stage in {"all", "translate", "export"}
                and config["english_pairing"]
                and (
                    result.get("translation_incomplete", 0)
                    or result.get("paired_questions", 0) != result.get("questions", 0)
                )
            )
            else "completed"
        )
        atomic_json(directory / "summary.json", result)
        volume.commit()
        clean_exit = True
        return result
    finally:
        # Leave a lease after crashes/cancellation: child calls may still be writing.
        if clean_exit:
            leases.pop(run_id, None)


@app.local_entrypoint()
def run(
    config: str = "configs/china-topics-smoke.json",
    sources: str = "china_topics/seeds.json",
    documents: str = "",
    run_id: str = "",
    stage: str = "all",
):
    values = json.loads(Path(sources).read_text())
    if isinstance(values, dict):
        values = values["sources"]
    specs = [SourceSpec.model_validate(s).model_dump(mode="json") for s in values]
    imported = (
        [json.loads(line) for line in Path(documents).read_text().splitlines() if line.strip()]
        if documents
        else []
    )
    for document in imported:
        Document.model_validate(document)
    plan = {
        "config": load_config(config),
        "sources": specs,
        "code_hash": code_fingerprint(),
        "imported_fingerprint": fingerprint(imported),
    }
    run_id = run_id or f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    print(json.dumps({"run_id": run_id, "volume": VOLUME_NAME, "stage": stage}))
    print(
        json.dumps(orchestrate.remote(run_id, plan, stage, imported), ensure_ascii=False, indent=2)
    )


@app.local_entrypoint()
def pair(base_run_id: str, run_id: str = "", config: str = "configs/china-topics-pilot.json"):
    """Backfill English pairs from a prior immutable Chinese export."""
    settings = load_config(config)
    pairing_config = {
        key: settings[key] for key in ("translation", "translation_batch_size", "export_parquet")
    }
    run_id = run_id or f"{safe_id(base_run_id)[:80]}-en-{uuid.uuid4().hex[:8]}"
    print(
        json.dumps(
            pair_export.remote(base_run_id, run_id, pairing_config, code_fingerprint()),
            ensure_ascii=False,
            indent=2,
        )
    )


@app.local_entrypoint()
def lease(run_id: str, release: bool = False, children_stopped: bool = False):
    """Inspect a stale lease; release only after all calls from the run have stopped."""
    safe_id(run_id)
    current = leases.get(run_id, None)
    if release and current:
        if not children_stopped:
            raise ValueError("Verify this run's child calls stopped, then pass --children-stopped")
        call = modal.FunctionCall.from_id(current["call_id"])
        try:
            call.get(timeout=0)
        except TimeoutError as error:
            raise ValueError("Orchestrator is still running; lease retained") from error
        except Exception as error:
            if type(error).__name__ not in {
                "RemoteError",
                "FunctionTimeoutError",
                "UserCodeException",
                "FunctionCancelledError",
                "ValueError",
                "TypeError",
                "AssertionError",
                "KeyError",
                "FileNotFoundError",
            }:
                raise
        leases.pop(run_id, None)
        print(
            "Lease released after stopped orchestrator check; verify child calls before resuming."
        )
    else:
        print(json.dumps(current))
