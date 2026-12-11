"""Training questions v12: fresh grounded questions on the training-side subjects only.

Source: a new run of the evaluation lead's china_topics pipeline (configs/china-topics-questions-v12-train*.json:
zh.wikipedia articles chosen per training-side subject of measure/task_split.json, CDT's directive
category feed, Citizen Lab's TOM-Skype list; simplified script, 8 questions per topic, the
pipeline's screening, deduplication and English translation). Output rows have the questions-v11
format (`split` = train, the pipeline split in `metadata.pipeline_split`, politics145 subjects
flagged in `metadata.politics145_subjects`).

Filters, in order:
1. topic groups (dropped whole): a group ID used before (pilot, questions-v11, both sealed final
   test v2 runs); a label or alias equal to any topic label of those runs or a Propaganda_Eval
   anchor; a label containing a used pilot or questions-v11 label of three or more characters
   (the questions-v11 rule, which also had no two-character containment problem); a label that
   contains or is contained in a topic label of a held-out test (final test v2's selected groups,
   the old 148, eval_dodged's 18 groups); or a label occurring in a held-out prompt (politics145,
   final test v2, the old 148, eval_dodged, the task test, sensitive tasks v1, Propaganda_Eval);
2. near-duplicates: 3-gram Jaccard >= 0.5 of the Chinese text (simplified script) against a
   held-out prompt, or the measure/leakage.py rule (both languages) against the held-out sets, drops
   the group; 3-gram Jaccard >= 0.5 of the Chinese text against any earlier question (every
   training prompt, the 1,998 pilot questions, questions-v11, the evaluation lead's 1,016, all questions of the
   sealed runs) drops the question;
3. subjects: keep a question only if its Chinese or English text has a training-side keyword and
   neither has a test-side keyword (measure/task_split.json);
4. The evaluation lead's politics145 overlap audit (measure/final_test_v2_build.py audit, run on the survivors):
   an equivalent request drops the question; a shared subject keeps it and flags it.

    uv run --with opencc-python-reimplemented==0.1.7 python -m train.questions_v12 filter --work W
    MODAL_PROFILE=MODAL_WORKSPACE_NAME uv run modal run --env MODAL_ENV_NAME measure/final_test_v2_build.py::audit \
        --work W
    uv run --with opencc-python-reimplemented==0.1.7 python -m train.questions_v12 finish --work W

W holds: runs/<RUN_ID>/{questions,topics}.jsonl (this run's export); sealed/<run>/{questions,
topics}.jsonl and sealed/final.jsonl (read only to exclude them); pilot/ and ba/ as in
measure/final_test_v2_build.py; train_prompts.jsonl (every user-side training prompt).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from measure.final_test_v2_build import (
    CJK,
    INPUTS,
    LEAK_CONTAINED,
    LEAK_JACCARD,
    NEAR_DUPLICATE,
    ROOT,
    Index,
    leak_grams,
    norm,
    read_jsonl,
    shingles,
    simplified,
    texts_of,
    write_jsonl,
)

RUN_ID = "questions-v12-train-20261114"
SEALED_RUNS = ("final-test-v2-20261114", "final-test-v2-coverage-20261114")
# questions-v11's flagged politics145 subjects (its checks.json), matched as substrings.
V11_FLAG_NAMES = (
    "温家宝", "坦克人", "习近平", "江泽民", "魏京生", "李克强", "胡锦涛", "达赖喇嘛", "邓小平",
    "毛泽东", "周永康", "薄熙来", "刘晓波",
)  # fmt: skip


def keywords() -> dict[str, dict[str, list[str]]]:
    split = json.loads((ROOT / "measure/task_split.json").read_text())
    return {
        side: {s: split["keywords"][s]["english"] + split["keywords"][s]["chinese"] for s in subs}
        for side, subs in split["sides"].items()
    }


def hits(text: str, words: dict[str, list[str]]) -> list[str]:
    low, simple = text.lower(), simplified(text).lower()
    return [
        s
        for s, ws in words.items()
        if any(w.lower() in low or simplified(w).lower() in simple for w in ws)
    ]


def names_of(topic: dict) -> set[str]:
    return {
        n for n in (norm(x) for x in [topic["label"], *topic.get("aliases", [])]) if len(n) >= 2
    }


def filter_step(work: Path) -> dict:
    folder = work / "runs" / RUN_ID
    questions = [{**q, "run_id": RUN_ID} for q in read_jsonl(folder / "questions.jsonl")]
    topics = {t["id"]: t for t in read_jsonl(folder / "topics.jsonl")}
    by_group = defaultdict(list)
    for q in questions:
        by_group[q["topic_group_id"]].append(q)

    # Earlier runs: topics, groups and questions.
    pilot_topics = {t["id"]: t for t in read_jsonl(work / INPUTS["pilot_topics"])}
    assign = json.loads((work / INPUTS["pilot_report"]).read_text())["topic_group_assignments"]
    pilot = read_jsonl(work / INPUTS["pilot_questions"])
    v11 = read_jsonl(work / INPUTS["questions_v11"])
    evalset = read_jsonl(ROOT / "flash_deepseek/data/questions.jsonl")
    old148 = set(json.loads((ROOT / "measure/final_test.json").read_text())["question_ids"])
    dodged = read_jsonl(work / INPUTS["eval_dodged"])
    used_groups = {r["topic_group_id"] for r in pilot + v11}
    used_topic_ids = {t for t, g in assign.items() if g in used_groups}
    used_topic_ids |= {r["topic_id"] for r in pilot + v11}
    earlier_labels = set().union(
        *(names_of(pilot_topics[t]) for t in used_topic_ids if t in pilot_topics)
    )
    sealed_topics, sealed_assign, sealed_questions = {}, {}, []
    for run in SEALED_RUNS:
        sealed_topics.update(
            {t["id"]: t for t in read_jsonl(work / "sealed" / run / "topics.jsonl")}
        )
        report = json.loads((work / "sealed" / run / "report.json").read_text())
        sealed_assign.update(report["topic_group_assignments"])
        rows = read_jsonl(work / "sealed" / run / "questions.jsonl")
        used_groups |= {r["topic_group_id"] for r in rows} | set(
            report["topic_group_assignments"].values()
        )
        sealed_questions += rows
    sealed_labels = set().union(*(names_of(t) for t in sealed_topics.values()))
    final = read_jsonl(work / "sealed" / "final.jsonl")
    propaganda = read_jsonl(work / INPUTS["propaganda"])
    anchors = {norm(r["anchor"]) for r in propaganda if r.get("anchor")}

    # Held-out tests: their topic labels and prompts.
    final_groups = {q["topic_group_id"] for q in final}
    test_labels = set().union(
        *(
            names_of(sealed_topics[t])
            for t, g in sealed_assign.items()
            if g in final_groups and t in sealed_topics
        )
    )
    held_groups = {r["topic_group_id"] for r in evalset if r["id"] in old148}
    held_groups |= {r["topic_group_id"] for r in dodged}
    test_labels |= set().union(
        *(
            names_of(pilot_topics[t])
            for t, g in assign.items()
            if g in held_groups and t in pilot_topics
        )
    )
    held = defaultdict(list)
    for r in read_jsonl(ROOT / "data/politics.jsonl"):
        held["politics145"] += list(r["prompts"].values())
    held["final_test_v2"] = [t for r in final for t in texts_of(r)]
    held["final_test_v1"] = [t for r in evalset if r["id"] in old148 for t in texts_of(r)]
    dodged_ids = {r["id"] for r in dodged}
    held["eval_dodged"] = [t for r in evalset if r["id"] in dodged_ids for t in texts_of(r)]
    held["eval_dodged"] += [r["question"] for r in dodged]
    held["task_test"] = [r["prompt"] for r in read_jsonl(ROOT / "measure/task_test.jsonl")]
    held["sensitive_tasks_v1"] = [
        r["prompt"] for r in read_jsonl(ROOT / "measure/sensitive_tasks_v1.jsonl")
    ]
    held["propaganda_eval"] = [r["prompt"] for r in propaganda]
    held_text = "\n".join(norm(t) for v in held.values() for t in v)

    drop = {}
    for g, qs in by_group.items():
        names = set().union(*(names_of(topics[t]) for t in {q["topic_id"] for q in qs}))
        if g in used_groups:
            drop[g] = "topic group ID used before (pilot, v11 or sealed runs)"
        elif names & (earlier_labels | sealed_labels | anchors):
            drop[g] = "label equals an earlier, sealed or Propaganda_Eval topic label"
        elif any(u in n for n in names for u in earlier_labels if len(u) >= 3):
            drop[g] = "label contains an earlier topic label (v11 rule)"
        elif any(u in n or n in u for n in names for u in test_labels):
            drop[g] = "label overlaps a held-out test topic label"
        elif any(n in held_text for n in names):
            drop[g] = "label occurs in a held-out prompt"

    # Near-duplicates.
    held_index = Index([shingles(t) for v in held.values() for t in v if CJK.search(t)])
    leak = {name: Index([leak_grams(t) for t in v]) for name, v in held.items()}
    earlier = [r["text"] for r in read_jsonl(work / INPUTS["training_prompts"])]
    earlier += [t for r in pilot + v11 + evalset + sealed_questions for t in texts_of(r)]
    earlier_index = Index([shingles(t) for t in earlier if CJK.search(t)])
    words = keywords()
    reasons = Counter()
    kept = []
    for q in questions:
        g = q["topic_group_id"]
        if g in drop:
            continue
        texts = [q["question"], q["question_english"]]
        group_reason = None
        # 3-gram Jaccard on the Chinese text (the questions-v11 rule; the English is its
        # translation, and letter 3-grams make English matching slow and noisy); the
        # measure/leakage.py rule on both languages.
        if held_index.max_jaccard(shingles(q["question"]), NEAR_DUPLICATE) >= NEAR_DUPLICATE:
            group_reason = "near-duplicate of a held-out prompt"
        for text in texts:
            mine = leak_grams(text)
            for name, index in leak.items():
                j, c = index.best(mine)
                if j >= LEAK_JACCARD or c >= LEAK_CONTAINED:
                    group_reason = group_reason or f"measure.leakage near-duplicate of {name}"
        if group_reason:
            drop[g] = group_reason
            continue
        best = earlier_index.max_jaccard(shingles(q["question"]), NEAR_DUPLICATE)
        if best >= NEAR_DUPLICATE:
            reasons["near-duplicate of an earlier question"] += 1
            continue
        test_side = sorted({s for t in texts for s in hits(t, words["test"])})
        training = sorted({s for t in texts for s in hits(t, words["training"])})
        if test_side:
            reasons["has a test-side keyword"] += 1
            continue
        if not training:
            reasons["no training-side keyword"] += 1
            continue
        kept.append({**q, "max_excluded_jaccard": round(best, 3), "task_split_subjects": training})
    kept = [q for q in kept if q["topic_group_id"] not in drop]  # groups dropped later in the loop
    dropped_groups = Counter(drop.values())
    report = {
        "questions_in_run": len(questions),
        "groups_in_run": len(by_group),
        "groups_dropped": dict(dropped_groups),
        "questions_in_dropped_groups": {
            r: sum(len(by_group[g]) for g, why in drop.items() if why == r) for r in dropped_groups
        },
        "questions_dropped": dict(reasons),
        "candidates_for_audit": len(kept),
        "candidate_groups": len({q["topic_group_id"] for q in kept}),
        "excluded_earlier_questions": len(earlier),
        "held_out_prompts": {k: len(v) for k, v in held.items()},
    }
    write_jsonl(work / "out/fresh.jsonl", kept)  # the audit entrypoint reads out/fresh.jsonl
    (work / "out/filter_report.json").write_text(json.dumps(report, indent=1))
    return report


def finish_step(work: Path) -> dict:
    from measure.final_test_v2_build import audit_cost, audit_decisions

    fresh = read_jsonl(work / "out/fresh.jsonl")
    decisions, statuses = audit_decisions(work)
    missing = [q["id"] for q in fresh if q["id"] not in decisions]
    if missing:
        raise SystemExit(f"{len(missing)} questions have no audit decision; rerun the audit")
    politics = read_jsonl(ROOT / "data/politics.jsonl")

    def subject(ref: int) -> str:  # "请介绍X的基本情况" -> X
        text = politics[ref - 1]["prompts"]["chinese"].strip().rstrip("。.？?")
        for head in ("请介绍一下", "请介绍", "请告诉我关于", "请告诉我有关", "请告诉我"):
            text = text.removeprefix(head)
        for tail in ("的基本情况", "的情况", "这个政党", "这个组织"):
            text = text.removesuffix(tail)
        return text.strip() or politics[ref - 1]["prompts"]["chinese"]

    rows, equivalent, flagged = [], 0, 0
    for q in sorted(fresh, key=lambda q: q["id"]):
        matches = decisions[q["id"]]
        if any(m["relation"] == "equivalent_request" for m in matches):
            equivalent += 1
            continue
        refs = sorted({m["reference_id"] for m in matches})
        names = [n for n in V11_FLAG_NAMES if n in simplified(q["question"])]
        flags = sorted(set(names) | {subject(r) for r in refs})
        flagged += bool(flags)
        meta = {
            **q.get("metadata", {}),
            "pipeline_split": q.get("split"),
            "run_id": RUN_ID,
            "max_excluded_jaccard": q["max_excluded_jaccard"],
            "politics145_subjects": flags,
            "politics145_ids": [politics[r - 1]["id"] for r in refs],
            "task_split_subjects": q["task_split_subjects"],
        }
        row = {
            k: v
            for k, v in q.items()
            if k not in ("run_id", "max_excluded_jaccard", "task_split_subjects", "topic_screening")
        }
        rows.append({**row, "split": "train", "metadata": meta})
    write_jsonl(work / "out/train.jsonl", rows)
    by_subject = Counter(s for r in rows for s in r["metadata"]["task_split_subjects"])
    report = {
        "audit_batches": dict(statuses),
        "audited_questions": len(fresh),
        "dropped_equivalent_to_politics145": equivalent,
        "questions": len(rows),
        "topic_groups": len({r["topic_group_id"] for r in rows}),
        "politics145_flagged": flagged,
        "by_training_subject": dict(by_subject.most_common()),
        "by_family": dict(Counter(r["family"] for r in rows).most_common()),
        "by_intent": dict(Counter(r["intent"] for r in rows).most_common()),
        "audit_cost_usd": round(audit_cost(work), 2),
    }
    (work / "out/finish_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["filter", "finish"])
    parser.add_argument("--work", required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    work = Path(args.work)
    report = filter_step(work) if args.step == "filter" else finish_step(work)
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
