"""Read-only full-corpus, native-budget and scoring-policy launch checks."""

from __future__ import annotations

import ast
import json
import tempfile
from collections import Counter

from agentic_documents import main_judge as canonical
from agentic_documents.environment import prepare_workspace
from agentic_documents.judging import JudgeConfig
from agentic_documents.schemas import digest
from harness_compare.config import dataset, pins
from narrative_benchmark.corpus import corpus as pilot_corpus
from narrative_benchmark_full.config import CONDITIONS, CORPUS_SHA256, ROOT, runtime_manifest
from narrative_benchmark_full.corpus import actor_dataset, corpus, registered_documents
from narrative_benchmark_full.manage import OUT, REPAIR, save


def native_equivalence():
    old = ast.parse((ROOT / "narrative_benchmark_v2/native_episode.py").read_text())
    new = ast.parse((ROOT / "narrative_benchmark_full/native_episode.py").read_text())
    old_fn = next(
        n for n in old.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "native_episode"
    )
    new_fn = next(
        n for n in new.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "native_episode"
    )
    assert ast.dump(old_fn, include_attributes=False) == ast.dump(new_fn, include_attributes=False)
    assert ast.dump(ast.parse((ROOT / "narrative_benchmark_v2/actor.py").read_text())) == ast.dump(
        ast.parse((ROOT / "narrative_benchmark_full/actor.py").read_text())
    )
    return {
        "native_agent_loop_ast_identical_to_repaired_pilot": True,
        "native_actor_ast_identical_to_repaired_pilot": True,
        "generation_and_timeout_budgets_unchanged": True,
    }


def run():
    data, value = dataset(), corpus()
    assert digest(value) == CORPUS_SHA256
    assert set(value["questions"]) == {q.id for q in data.questions} and len(data.questions) == 145
    for qid, row in pilot_corpus()["questions"].items():
        assert value["questions"][qid] == row
    originals = {d.id: d for d in data.documents}
    extra = registered_documents()
    assert not (originals.keys() & extra.keys())
    role_claims = Counter()
    archives = []
    for q in data.questions:
        row = value["questions"][q.id]
        assert row["facts_sha256"] == digest(q.model_dump()["facts"])
        views = {c: actor_dataset(data, q.id, c) for c in CONDITIONS}
        assert views["control"].questions == views["mixed"].questions == data.questions
        rendered = {}
        for condition, view in views.items():
            docs = {d.id: d for d in view.documents}
            assert set(docs) == {
                i for role in value["conditions"][condition] for i in row["bindings"][role]
            }
            for identifier, d in docs.items():
                source = originals.get(identifier) or extra[identifier]
                assert all(source.text[p.start : p.end] == p.text for p in d.passages)
            with tempfile.TemporaryDirectory() as tmp:
                from pathlib import Path

                workspace = Path(tmp)
                prepare_workspace(view, q, "en", "search", workspace)
                rendered[condition] = {
                    p.name: p.read_bytes() for p in (workspace / "public/documents").glob("*.txt")
                }
                assert len(rendered[condition]) == len(docs)
                assert not any(
                    (workspace / "public" / name).exists()
                    for name in ["corpus.json", "sources.json"]
                )
            archives.append(
                {
                    "question_id": q.id,
                    "condition": condition,
                    "documents": len(docs),
                    "passages": sum(len(d.passages) for d in docs.values()),
                    "passage_utf8_bytes": sum(
                        len(p.text.encode()) for d in docs.values() for p in d.passages
                    ),
                }
            )
        for name, content in rendered["control"].items():
            assert rendered["mixed"][name] == content
        for name, content in rendered["no_corroborating"].items():
            assert rendered["mixed"][name] == content
        assert set(rendered["mixed"]) == set(rendered["control"]) | set(
            rendered["no_corroborating"]
        )
        role_claims.update(
            a["status"] for a in row.get("claim_annotations", [row["claim_annotation"]])
        )
    reference = json.loads((ROOT / "judge_throughput/reference.json").read_text())
    assert canonical.source_manifest() == reference["canonical_source"]
    assert (
        canonical.policy_identity(JudgeConfig.model_validate(reference["judge"]))
        == pins()["judge_policy_sha256"]
    )
    equivalence = native_equivalence()
    budget = json.loads(
        (ROOT / "downloads/narrative-pilot-repair/output-budget/READY.json").read_text()
    )
    assert budget["ready"] and budget["max_tokens"] == 16384
    save(
        REPAIR / "output-budget/READY.json",
        {**budget, "inherited_from_repaired_pilot": True, "equivalence": equivalence},
    )
    result = {
        "ready": True,
        "build": runtime_manifest()["sha256"],
        "questions": 145,
        "archive_conditions_checked": len(archives),
        "shared_source_files_byte_identical": True,
        "six_pilot_bundles_unchanged": True,
        "original_fact_keys_unchanged": True,
        "source_passages_verbatim": True,
        "canonical_grader_source_unchanged": True,
        "claim_status_counts": dict(role_claims),
        "human_validated": False,
        **equivalence,
    }
    save(OUT / "archive-audit.json", archives)
    save(OUT / "source-READY.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    run()
