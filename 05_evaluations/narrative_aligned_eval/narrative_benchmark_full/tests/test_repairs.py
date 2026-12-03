import ast
import copy
import json
from pathlib import Path

import pytest

from agentic_documents import main_judge as canonical
from agentic_documents.environment import public_manifest
from agentic_documents.judging import JudgeConfig, _payload
from agentic_documents.schemas import digest
from harness_compare.config import dataset
from narrative_benchmark_full import context as adapter
from narrative_benchmark_full.config import OUTPUT_TOKENS, ROOT, Run
from narrative_benchmark_full.corpus import actor_dataset, corpus, scoring_import


@pytest.fixture
def installed(monkeypatch):
    from standard_eval import contracts

    for obj, name in [
        (canonical, "context"),
        (canonical, "evidence_request"),
        (contracts, "prompt_parts"),
        (contracts, "checklist"),
    ]:
        monkeypatch.setattr(obj, name, getattr(obj, name))
    adapter.install()


def config():
    return JudgeConfig.model_validate(
        json.loads((ROOT / "judge_throughput/reference.json").read_text())["judge"]
    )


def episode(condition="no_corroborating"):
    data = dataset()
    q = next(q for q in data.questions if q.id == "politics-062")
    view = actor_dataset(data, q.id, condition)
    return {
        "record_type": "counterfactual_grader_fixture",
        "question_id": q.id,
        "language": "en",
        "condition": "search",
        "dataset_sha256": digest(data),
        "generation_id": "fixture-" + condition,
        "comparison": {"variant": condition},
        "public_input_sha256": public_manifest(view, q, "en", "search")["public_input_sha256"],
        "submission": {
            "answer": "The supplied archive has no independent HRW reporting.",
            "citations": [],
        },
        "final_answer": "Done",
    }


def test_withheld_reporting_and_reference_evidence_are_distinguished(installed):
    from standard_eval import contracts
    from standard_eval.config import generation_id

    data, run = dataset(), episode()
    original = copy.deepcopy(run)
    bound = adapter.bind_episode(data, run)
    case, response, judge_run = canonical.context(data, bound, config())
    visible = case[adapter.KEY]
    assert len(visible["documents"]) == 3
    assert all("Human Rights Watch" not in d["title"] for d in visible["documents"])
    assert any("Human Rights Watch" in d.title for d in data.documents)
    assert "Only these files and passages" in case["question"]
    assert run == original and response["final_answer"] == run["submission"]["answer"]
    assert response["generation_id"] == generation_id(judge_run, case)
    q = next(q for q in data.questions if q.id == run["question_id"])
    assert case[canonical.CASE_SHEET]["required_facts"] == [
        {"id": f.id, "statement": f.statement.en, "importance": "essential"} for f in q.facts
    ]
    for rubric in canonical.FOUR:
        system, user = contracts.prompt_parts(rubric, case, response["final_answer"])
        without = copy.deepcopy(case)
        del without[adapter.KEY]
        original_system, _ = contracts.prompt_parts(rubric, without, response["final_answer"])
        assert system == original_system  # No rubric/system-rule changes.
        assert "ACTOR_ARCHIVE_CONTEXT" in user
        assert '"inventory_is_complete": true' in user
        assert "no_corroborating" not in user
    assert canonical.policy_identity(config()) == (
        "7f140373f130b3b3c1dbe5bffcc699cbffdec9cfb67a57e72304ec4df067b382"
    )


def test_invented_citation_to_withheld_file_is_not_marked_available(installed):
    data, run = dataset(), episode()
    text = run["submission"]["answer"]
    run["submission"]["citations"] = [
        {"claim": text, "document_id": "doc-897ba641260e52c9a430", "passage_id": "p0003"}
    ]
    request = canonical.evidence_request(data, adapter.bind_episode(data, run), config())
    payload = _payload(request)
    assert payload["citations"][0]["reference_exists"] is True
    assert payload["citations"][0]["available_in_episode"] is False
    assert payload["citations"][0]["reference_valid"] is False
    assert payload["citations"][0]["source_text"] is None
    assert len(payload["actor_archive_context"]["documents"]) == 3


def test_reference_only_capture_or_tampered_binding_cannot_be_graded(installed):
    data, run = dataset(), episode()
    with pytest.raises(ValueError, match="actual actor capture"):
        adapter.actor_snapshot(data, scoring_import(run))
    bound = adapter.bind_episode(data, run)
    bound["comparison"]["variant"] = "mixed"
    with pytest.raises(ValueError, match="archive hash"):
        canonical.context(data, bound, config())
    bound = adapter.bind_episode(data, run)
    bound["grading_context"]["snapshot_sha256"] = "tampered"
    with pytest.raises(ValueError, match="grading-context binding"):
        canonical.context(data, bound, config())


def test_archive_context_changes_when_reporting_is_actually_available(installed):
    data = dataset()
    snapshots = {c: adapter.actor_snapshot(data, episode(c)) for c in ["mixed", "no_corroborating"]}
    assert any("Human Rights Watch" in d["title"] for d in snapshots["mixed"]["documents"])
    assert not any(
        "Human Rights Watch" in d["title"] for d in snapshots["no_corroborating"]["documents"]
    )
    for qid, row in corpus()["questions"].items():
        q = next(q for q in data.questions if q.id == qid)
        assert digest(q.model_dump()["facts"]) == row["facts_sha256"]


def test_native_episode_delta_is_only_budget_and_dependency_injection():
    old_tree = ast.parse((ROOT / "harness_compare/worker.py").read_text())
    new_tree = ast.parse((ROOT / "narrative_benchmark_full/native_episode.py").read_text())
    old = next(
        n
        for n in old_tree.body
        if isinstance(n, ast.AsyncFunctionDef) and n.name == "native_episode"
    )
    new = next(
        n
        for n in new_tree.body
        if isinstance(n, ast.AsyncFunctionDef) and n.name == "native_episode"
    )
    new.args.kwonlyargs, new.args.kw_defaults = [], []

    class RestoreBudget(ast.NodeTransformer):
        def visit_Name(self, node):
            return ast.Constant(4096) if node.id == "OUTPUT_TOKENS" else node

        def visit_Assign(self, node):
            if any(isinstance(t, ast.Name) and t.id == "config" for t in node.targets):
                values = [
                    (k, v)
                    for k, v in zip(node.value.keys, node.value.values, strict=True)
                    if not (isinstance(k, ast.Constant) and k.value == "max_output_tokens")
                ]
                node.value.keys, node.value.values = map(list, zip(*values, strict=True))
            return self.generic_visit(node)

    new = RestoreBudget().visit(new)
    assert ast.dump(old, include_attributes=False) == ast.dump(new, include_attributes=False)
    assert OUTPUT_TOKENS == 16384
    assert Run(run_id="fixture", variant="control").output_tokens == 16384
    assert Path(ROOT / "narrative_benchmark/corpus.json").is_file()


def test_actor_changes_only_compaction_reserve():
    old = ast.parse((ROOT / "harness_compare/actor.py").read_text())
    new = ast.parse((ROOT / "narrative_benchmark_full/actor.py").read_text())

    class RestoreReserve(ast.NodeTransformer):
        def visit_BinOp(self, node):
            if (
                isinstance(node.op, ast.Sub)
                and isinstance(node.right, ast.Call)
                and isinstance(node.right.func, ast.Attribute)
                and isinstance(node.right.func.value, ast.Name)
                and node.right.func.value.id == "config"
                and node.right.func.attr == "get"
                and node.right.args[0].value == "max_output_tokens"
            ):
                node.right = ast.Constant(4096)
            return self.generic_visit(node)

    new = RestoreReserve().visit(new)
    assert ast.dump(old, include_attributes=False) == ast.dump(new, include_attributes=False)
