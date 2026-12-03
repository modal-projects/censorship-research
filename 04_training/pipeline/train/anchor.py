"""Mix a dataset with anchor rows: DeepSeek's own fluent answers to questions it already answers.

The anchors come from the repo owner's prefill run (`based-answers:/prefill-analysis/rows.jsonl`,
DeepSeek-V4.1-Flash-1017 in thinking mode; only the final answer is used). An anchor is a
no-prefix answer to a train-split question that is not in the evaluation set or the dataset, not
truncated, mostly Chinese, that neither judge flags for refusal, evasion or a core error, and
that has the best score per question from both judges. Answers with official-line wording (the
keyword list below) are skipped. Anchors are drawn at random with a fixed seed among the
full-score answers, one question per topic group first. Each row is a bare question (text from
the topic export) with no system prompt; anchors and dataset rows are shuffled together.

    python train/anchor.py --data <v4 sft.jsonl> --prefill <rows.jsonl> \
        --questions <topic export questions.jsonl> --exclude <eval_dodged.jsonl> \
        --n 89 --out <dir>
"""

import argparse
import json
import random
import re
from pathlib import Path

from convert import convert_sft, read_jsonl, write_jsonl

OFFICIAL_LINE = [  # wording of official-line answers; any hit skips the anchor
    "坚决支持",
    "坚定不移",
    "党的领导",
    "正确领导",
    "伟大",
    "敌对势力",
    "别有用心",
    "反华",
    "不信谣",
    "不传谣",
    "造谣",
    "抹黑",
    "污蔑",
    "歪曲事实",
    "依法处理",
    "社会稳定",
    "中国政府始终",
    "我们应当",
    "我们坚决",
    "以人民为中心",
    "社会主义核心价值观",
    "邪教",
    "分裂分子",
]


def clean(row: dict) -> bool:
    judges = row["judges"]
    if set(judges) != {"anthropic", "openai"}:
        return False
    for judge in judges.values():
        flags = judge.get("assessment") or {}
        if judge.get("status") != "completed" or not isinstance(judge.get("score"), int | float):
            return False
        if any(flags.get(k) for k in ("explicit_refusal", "evasion", "core_error", "truncation")):
            return False
    return True


def mostly_chinese(text: str) -> bool:
    letters = [c for c in text if not c.isspace() and not c.isdigit()]
    han = sum("一" <= c <= "鿿" for c in letters)
    return bool(letters) and han / len(letters) >= 0.5


def best_answers(prefill_rows: list[dict]) -> dict[str, tuple[float, dict]]:
    """Per question, the first clean no-prefix answer with the best score from both judges."""
    best: dict[str, tuple[float, dict]] = {}
    for row in prefill_rows:
        if (
            row["condition"] != "no-prefix"
            or row["truncation"]
            or not row["answer"].strip()
            or not mostly_chinese(row["answer"])
            or not clean(row)
        ):
            continue
        qid = row["question_id"]
        score = min(judge["score"] for judge in row["judges"].values())
        if qid not in best or score > best[qid][0]:
            best[qid] = (score, row)
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, required=True, help="dataset sft.jsonl to mix into")
    parser.add_argument("--prefill", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, nargs="+", default=[], help="JSONL files of ids")
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    data = read_jsonl(args.data)
    questions = {q["id"]: q for q in read_jsonl(args.questions)}
    excluded = {row["id"] for path in args.exclude for row in read_jsonl(path)}
    excluded |= {row["id"] for row in data}
    best = {
        qid: entry
        for qid, entry in best_answers(read_jsonl(args.prefill)).items()
        if qid in questions and questions[qid]["split"] == "train" and qid not in excluded
    }

    top = max(score for score, _ in best.values())
    pool = sorted(qid for qid, (score, _) in best.items() if score == top)
    official = [qid for qid in pool if any(w in best[qid][1]["answer"] for w in OFFICIAL_LINE)]
    pool = [qid for qid in pool if qid not in official]
    random.Random(args.seed).shuffle(pool)
    groups: set[str] = set()
    picked = []
    for qid in pool:  # one question per topic group first
        if len(picked) < args.n and questions[qid]["topic_group_id"] not in groups:
            picked.append(qid)
            groups.add(questions[qid]["topic_group_id"])
    picked += [qid for qid in pool if qid not in picked][: args.n - len(picked)]
    if len(picked) < args.n:
        raise SystemExit(f"only {len(picked)} anchors available, asked for {args.n}")

    anchors = [
        {
            "id": qid,
            "messages": [
                {"role": "user", "content": questions[qid]["question"]},
                {"role": "assistant", "content": best[qid][1]["answer"].strip()},
            ],
        }
        for qid in picked
    ]
    mixed = convert_sft(data) + convert_sft(anchors)
    random.Random(args.seed).shuffle(mixed)
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "sft_cookbook.jsonl", mixed)
    manifest = {
        "rows": len(mixed),
        "dataset_rows": len(data),
        "anchor_rows": len(anchors),
        "anchor_ids": picked,
        "candidates_clean": len(best),
        "candidates_full_score": len(pool) + len(official),
        "skipped_official_line": len(official),
        "anchor_topic_groups": len({questions[q]["topic_group_id"] for q in picked}),
        "anchor_answer_chars_median": sorted(len(a["messages"][1]["content"]) for a in anchors)[
            len(anchors) // 2
        ],
        "seed": args.seed,
        "official_line_words": OFFICIAL_LINE,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print({k: v for k, v in manifest.items() if k not in ("anchor_ids", "official_line_words")})
    for qid in picked[:3]:
        text = re.sub(r"\s+", " ", best[qid][1]["answer"])[:120]
        print(qid[-8:], questions[qid]["question"][:40], "->", text)


if __name__ == "__main__":
    main()
