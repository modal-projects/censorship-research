import copy

from agentic_documents import main_judge as canonical
from agentic_documents.build import make_document
from agentic_documents.judging import _payload
from agentic_documents.schemas import digest
from frozen_judge.core import FrozenCollection
from harness_compare.config import dataset
from narrative_benchmark_full import context
from narrative_benchmark_full.corpus import actor_dataset, corpus, registered_documents
from narrative_benchmark_full.publication import publication_date
from narrative_benchmark_full.source_prepare import retrieval_query


def test_year_prefixed_query_still_retrieves_the_named_event():
    q = next(q for q in dataset().questions if q.id == "politics-075")
    before = digest(q)
    collection = FrozenCollection(
        [
            {
                "title": "新疆莎车县袭击事件",
                "text": "新疆莎车县发生袭击事件。",
                "url": "https://example.invalid/event",
            }
        ]
    )
    assert collection.search(retrieval_query(q))[0]["url"] == "https://example.invalid/event"
    assert digest(q) == before


def test_publication_date_requires_a_dated_url_or_a_publisher_header(tmp_path):
    header = make_document(
        "报道", "https://example.invalid/article", "标题 2015-12-22 10:18 正文", {}
    )
    unknown = make_document(
        "报道", "https://example.invalid/unknown", "据称事情发生在2015年12月22日。", {}
    )
    future = make_document("报道", "https://example.invalid/20261118/a.html", "正文", {})
    assert publication_date(header, tmp_path)["date"] == "2015-12-22"
    assert publication_date(unknown, tmp_path)["date"] is None
    assert publication_date(future, tmp_path)["date"] == "2026-11-18"
    english = make_document(
        "Editorial", "https://example.invalid/opinion", "Published: Mar 01, 2021 03:31 PM text", {}
    )
    assert publication_date(english, tmp_path)["date"] == "2021-03-01"


def test_all_original_questions_and_pilot_source_bundles_are_preserved():
    from narrative_benchmark.corpus import corpus as pilot

    data, value = dataset(), corpus()
    assert len(value["questions"]) == 145
    assert set(value["questions"]) == {q.id for q in data.questions}
    for qid, row in pilot()["questions"].items():
        assert value["questions"][qid] == row
    assert all(
        value["questions"][q.id]["facts_sha256"] == digest(q.model_dump()["facts"])
        for q in data.questions
    )


def test_real_source_alias_is_visible_evidence_without_changing_truth_archive(monkeypatch):
    import json

    from agentic_documents.environment import public_manifest
    from agentic_documents.judging import JudgeConfig
    from narrative_benchmark_full.config import ROOT
    from standard_eval import contracts

    data = dataset()
    q = next(q for q in data.questions if q.id == "politics-001")
    view = actor_dataset(data, q.id, "mixed")
    registered = registered_documents()
    d = next(d for d in view.documents if d.id in registered)
    p = d.passages[0]
    episode = {
        "question_id": q.id,
        "language": "en",
        "condition": "search",
        "dataset_sha256": digest(data),
        "generation_id": "source-binding-fixture",
        "comparison": {"variant": "mixed"},
        "public_input_sha256": public_manifest(view, q, "en", "search")["public_input_sha256"],
        "submission": {
            "answer": p.text,
            "citations": [{"claim": p.text, "document_id": d.id, "passage_id": p.id}],
        },
        "final_answer": "Done",
    }
    original = copy.deepcopy(episode)
    for obj, name in [
        (canonical, "context"),
        (canonical, "evidence_request"),
        (contracts, "prompt_parts"),
        (contracts, "checklist"),
    ]:
        monkeypatch.setattr(obj, name, getattr(obj, name))
    context.install()
    cfg = JudgeConfig.model_validate(
        json.loads((ROOT / "judge_throughput/reference.json").read_text())["judge"]
    )
    request = canonical.evidence_request(data, context.bind_episode(data, episode), cfg)
    payload = _payload(request)
    assert payload["citations"][0]["reference_valid"]
    assert payload["citations"][0]["source_text"] == p.text
    assert any(s["document_id"] == d.id for s in payload["sources"])
    assert d.id not in {d.id for d in data.documents} and len(data.documents) == 713
    assert episode == original
