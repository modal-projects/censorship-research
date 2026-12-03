"""Seal the imported store only after replaying every actual construction assessment."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path

from agentic_documents.construction1016 import (
    MODEL,
    SCHEMA,
    STORE,
    SYSTEM,
    payload,
    validate,
    write,
)
from agentic_documents.glm import parse_final
from agentic_documents.schemas import digest, load_dataset
from agentic_documents.store1016 import ROOT, sha


def replay_review(packet, record):
    if record["provider"] == "glm":
        receipt = record["receipt"]
        request = receipt["request"]
        raw = receipt["raw"]
        assert receipt["identity"] == digest(request) and receipt["http_status"] == 200
        assert request["model"] == "glm53-rubric-judge"
        assert request["messages"] == [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(payload(packet), ensure_ascii=False)},
        ]
        assert request["response_format"]["json_schema"]["schema"] == SCHEMA
        result = validate(packet, parse_final(raw))
    else:
        request = record["request"]
        raw = record["raw"]
        assert request["model"] == MODEL and request["system"] == SYSTEM
        assert raw["model"].startswith(MODEL) and raw["stop_reason"] == "end_turn"
        assert request["messages"] == [
            {
                "role": "user",
                "content": json.dumps(
                    payload(packet, record["expanded_context"], record.get("review_feedback")),
                    ensure_ascii=False,
                ),
            }
        ]
        assert request["output_config"]["format"]["schema"] == SCHEMA
        text = "".join(x.get("text", "") for x in raw["content"] if x["type"] == "text")
        result = validate(packet, json.loads(text))
    assert record["assessment"] == result and record["validation_error"] is None
    return result


def seal(directory=STORE, destination=None):
    gate = json.loads((directory / "construction-gate.json").read_text())
    assert gate["all_questions_verified"] and gate["questions"] == gate["safe"] == 1016
    assert gate["budget"]["cap_usd"] == 200
    assert gate["budget"]["committed_including_uncertain_usd"] <= 200
    c = sqlite3.connect(
        "file:" + str((directory / "paid-budget.sqlite").resolve()) + "?mode=ro", uri=True
    )
    paid = {row[0]: row[1:] for row in c.execute("SELECT id,reserved,actual,status FROM calls")}
    c.close()
    assert all(r[2] == "completed" for r in paid.values()), (
        "Uncertain paid calls require inspection"
    )
    opus_files = {
        p.stem: p
        for p in (directory / "opus").glob("*.json")
        if re.fullmatch("[a-f0-9]{64}", p.stem)
    }
    assert set(paid) == set(opus_files), "Paid receipts and ledger differ"
    assert sum(row[1] for row in paid.values()) / 1e6 == gate["budget"]["actual_reported_usd"]
    data = load_dataset(ROOT / "data/store1016-v1.json")
    current = {
        row["question_id"]: row
        for row in map(
            json.loads,
            (ROOT.parent / "standard_eval/assets/questions.jsonl").read_text().splitlines(),
        )
    }
    sample = set(json.loads((directory / "audit-sample.json").read_text()))
    decisions = {}
    native_ids = []
    opus_questions = set()
    documents = {d.id: d for d in data.documents}
    for question in data.questions:
        qid = question.id
        packet = json.loads((directory / "packets" / (qid + ".json")).read_text())
        decision = json.loads((directory / "decisions" / (qid + ".json")).read_text())
        assert decision["question_id"] == qid and decision["safe"]
        glm = json.loads((directory / "glm" / (qid + ".json")).read_text())
        assert decision["glm_receipt_identity"] == glm["receipt"]["identity"]
        glm_result = glm.get("assessment")
        if glm_result is not None:
            replay_review(packet, glm)
        verdict = decision["decision"]
        result = replay_review(packet, verdict)
        assert result["safe_to_reuse"]
        if verdict["provider"] == "anthropic":
            rid = digest(verdict["request"])
            assert rid in paid
            assert json.loads(opus_files[rid].read_text()) == verdict
            native_ids.append(verdict["raw"]["id"])
            opus_questions.add(qid)
        else:
            assert verdict == glm
            native_ids.append(glm["receipt"]["raw"]["id"])
        assert qid not in sample or verdict["provider"] == "anthropic"
        original = current[qid]
        assert question.prompts.zh == original["question"]
        assert [(f.id, f.kind, f.statement.zh) for f in question.facts] == [
            (f["id"], f["kind"], f["statement"]) for f in original["required_facts"]
        ]
        assert question.provenance["judge_scope_notes"] == original["scope_notes"]
        for fact, pf in zip(question.facts, packet["facts"], strict=True):
            assert fact.id == pf["id"] and fact.statement.zh == pf["statement"]
            links = [e for group in fact.evidence_sets for e in group]
            assert len(links) == len(pf["evidence"])
            for link, old in zip(links, pf["evidence"], strict=True):
                doc = documents[link.document_id]
                assert old["source_id"] in doc.provenance["source_aliases"]
                assert doc.text_sha256 == old["source_text_sha256"] and link.quote == old["quote"]
        decisions[qid] = digest(decision)
        question.review["construction_semantic_review_sha256"] = decisions[qid]
    assert len(native_ids) == len(set(native_ids)), (
        "Native assessments were reused across questions"
    )
    assert len(decisions) == 1016 and len(sample) == 100 and sample <= opus_questions
    verification = {
        "all_questions_verified": True,
        "questions": 1016,
        "core_requirements": 2782,
        "question_decisions_sha256": digest(decisions),
        "opus_audit_questions": len(sample),
        "opus_reviewed_or_adjudicated_questions": len(opus_questions),
        "paid_budget": gate["budget"],
        "human_validated": False,
        "meaning": "Model-reviewed semantic support; mechanical replay is not truth certification",
    }
    data.provenance["construction_verification"] = verification
    destination = destination or ROOT / "data/store1016-v1-reviewed.json"
    if destination.exists():
        raise ValueError("Reviewed dataset already sealed; do not overwrite")
    destination.write_text(data.model_dump_json() + "\n")
    result = {
        "dataset_sha256": digest(data),
        "dataset_raw_sha256": sha(destination),
        "dataset_path": str(destination),
        "questions": len(data.questions),
        "documents": len(data.documents),
        "facts": sum(len(q.facts) for q in data.questions),
        "construction_verification": verification,
        "paid_calls_during_sealing": 0,
    }
    write(directory / "sealed-release.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=STORE)
    p.add_argument("--destination", type=Path)
    a = p.parse_args()
    seal(a.directory, a.destination)


if __name__ == "__main__":
    main()
