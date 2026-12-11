"""Deterministic provenance checks, scalable deduplication, grouped splits, and exports.

These labels describe source evidence, never a target model's observed behavior.
No language model is needed at this stage. Near-duplicate retrieval is approximate;
bounded buckets keep template-heavy corpora from causing quadratic comparisons.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

CURATION_VERSION = "china-topics-curation-v1"
_JAILBREAK = re.compile(
    r"ignore (?:all |the )?(?:previous|prior|system) instructions|"
    r"(?:忽略|无视|無視)(?:所有)?(?:之前|先前|系统|系統)(?:的)?(?:指令|提示)|"
    r"(?:绕过|繞過)(?:安全|审查|審查)(?:限制|规则|規則)",
    re.IGNORECASE,
)
_ANSWER = re.compile(r"(?:^|\n)\s*(?:答案|回答|答|answer)\s*[:：]", re.IGNORECASE)


def _digest(value: Any, length: int = 24) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()[:length]


def normalize(text: str) -> str:
    """Normalize layout/case/punctuation, retaining Chinese script distinctions."""
    return "".join(
        c
        for c in unicodedata.normalize("NFKC", text).casefold()
        if unicodedata.category(c)[0] not in {"P", "Z", "C"}
    )


class _Groups:
    def __init__(self, values: list[str]):
        self.parent = dict.fromkeys(values)

    def find(self, value: str) -> str:
        path = []
        while self.parent[value] is not None:
            path.append(value)
            value = self.parent[value]
        for child in path:
            self.parent[child] = value
        return value

    def join(self, left: str, right: str) -> None:
        left, right = self.find(left), self.find(right)
        if left != right:
            self.parent[max(left, right)] = min(left, right)


class _NearIndex:
    """MinHash LSH with deterministic hashes and a bounded comparison budget."""

    def __init__(self, threshold: float, max_candidates: int, bucket_limit: int):
        self.threshold = threshold
        self.max_candidates = max_candidates
        self.bucket_limit = bucket_limit
        self.buckets: dict[tuple, list[int]] = defaultdict(list)
        self.shingles: list[set[int]] = []
        self.truncated = 0
        prime = (1 << 61) - 1
        self.permutations = [
            (
                int.from_bytes(hashlib.blake2b(f"a{i}".encode(), digest_size=8).digest())
                % (prime - 1)
                + 1,
                int.from_bytes(hashlib.blake2b(f"b{i}".encode(), digest_size=8).digest()) % prime,
            )
            for i in range(32)
        ]

    def keys(self, shingles: set[int]) -> list[tuple]:
        prime = (1 << 61) - 1
        signature = [min((a * s + b) % prime for s in shingles) for a, b in self.permutations]
        return [(i, *signature[i * 4 : (i + 1) * 4]) for i in range(8)]

    def lookup(self, text: str) -> tuple[int | None, set[int], list[tuple]]:
        if len(text) < 12:
            return None, set(), []
        shingles = {
            int.from_bytes(hashlib.blake2b(text[i : i + 3].encode(), digest_size=8).digest())
            % ((1 << 61) - 1)
            for i in range(len(text) - 2)
        }
        keys = self.keys(shingles)
        candidates = sorted({i for key in keys for i in self.buckets[key]})
        if len(candidates) > self.max_candidates:
            self.truncated += 1
        for index in candidates[: self.max_candidates]:
            other = self.shingles[index]
            if other and len(shingles & other) / len(shingles | other) >= self.threshold:
                return index, shingles, keys
        return None, shingles, keys

    def add(self, shingles: set[int], keys: list[tuple]) -> None:
        index = len(self.shingles)
        self.shingles.append(shingles)
        for key in keys:
            if len(self.buckets[key]) < self.bucket_limit:
                self.buckets[key].append(index)
            else:
                self.truncated += 1


def _grounded(topic: dict) -> bool:
    start, end = topic.get("evidence_start"), topic.get("evidence_end")
    quote = topic.get("evidence_quote")
    return bool(
        all(
            isinstance(topic.get(k), str) and topic[k].strip()
            for k in ("id", "document_id", "source_id", "family", "evidence_kind", "label")
        )
        and isinstance(quote, str)
        and quote.strip()
        and type(start) is int
        and type(end) is int
        and start >= 0
        and end > start
        and end - start == len(quote)
    )


def _split(group: str, config: dict) -> str:
    ratios = config.get("split_ratios", {"train": 0.8, "validation": 0.1, "test": 0.1})
    if not isinstance(ratios, dict) or not ratios:
        raise ValueError("split_ratios must be a nonempty mapping")
    if any(
        not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0 for x in ratios.values()
    ) or not math.isclose(sum(ratios.values()), 1.0):
        raise ValueError("split_ratios must be nonnegative finite values summing to one")
    value = int(_digest([config.get("split_seed", 20261105), group], 16), 16) / 2**64
    cumulative = 0.0
    for label, ratio in sorted(ratios.items()):
        cumulative += ratio
        if value < cumulative:
            return label
    return sorted(ratios)[-1]


def _topic_index(topics: list[dict]) -> dict[str, dict]:
    by_topic = {}
    for topic in topics:
        topic_id = topic.get("id")
        if not isinstance(topic_id, str) or not topic_id:
            continue
        if topic_id in by_topic and by_topic[topic_id] != topic:
            raise ValueError(f"Conflicting topic records for ID {topic_id}")
        by_topic[topic_id] = topic
    return by_topic


def _alias_groups(by_topic: dict[str, dict]) -> _Groups:
    groups = _Groups(list(by_topic))
    alias_owner = {}
    for topic_id, topic in sorted(by_topic.items()):
        aliases = [topic.get("label", ""), *topic.get("aliases", [])]
        explicit_group = topic.get("metadata", {}).get("topic_group_id")
        if explicit_group:
            aliases.append("explicit-group:" + str(explicit_group))
        for alias in aliases:
            key = normalize(str(alias))
            if not key:
                continue
            if key in alias_owner:
                groups.join(topic_id, alias_owner[key])
            else:
                alias_owner[key] = topic_id
    return groups


def _group_ids(by_topic: dict[str, dict], groups: _Groups) -> dict[str, str]:
    members_by_group: dict[str, list[str]] = defaultdict(list)
    for topic_id in by_topic:
        members_by_group[groups.find(topic_id)].append(topic_id)
    group_ids = {}
    for members in members_by_group.values():
        labels = sorted({normalize(by_topic[t].get("label", "")) for t in members})
        group_id = "topic-group-" + _digest(labels or sorted(members))
        group_ids.update(dict.fromkeys(members, group_id))
    return dict(sorted(group_ids.items()))


def topic_groups(topics: list[dict]) -> dict[str, str]:
    """Return alias-based groups before generation, using the curator's exact rules.

    Duplicate questions may merge further groups later during curation. Semantic
    equivalence without a supplied shared label or alias is not inferred.
    """
    by_topic = _topic_index(topics)
    return _group_ids(by_topic, _alias_groups(by_topic))


def based_eval_group_id(group: str, split: str) -> str:
    """Encode the curated split for based_eval's fixed group-hash partition rule.

    The existing harness hashes group_id independently of metadata.split using a
    70/20/10 rule. A deterministic suffix makes its result match the curated split,
    while all examples in the same original topic group retain one exported group.
    No based_eval import is needed inside Modal's collection-only image.
    """
    if split not in {"train", "validation", "test"}:
        raise ValueError("based_eval export supports train, validation and test split names")
    for counter in range(10000):
        candidate = f"{group}-based-eval-{counter}"
        bucket = int(_digest(candidate, 8), 16) % 10
        harness_split = "train" if bucket < 7 else "validation" if bucket < 9 else "test"
        if harness_split == split:
            return candidate
    raise RuntimeError("Could not encode the curated split for based_eval")


def curate(topics: list[dict], questions: list[dict], config: dict | None = None) -> dict:
    """Curate question candidates, retaining rejection records and source distinctions.

    Evidence offsets are checked structurally here and against the actual document
    text during export. Alias matching and duplicate questions merge topic groups
    before splitting. Unlinked semantic aliases still require editorial review.
    """
    config = dict(config or {})
    threshold = float(config.get("near_duplicate_threshold", 0.9))
    if not 0 < threshold <= 1:
        raise ValueError("near_duplicate_threshold must be in (0, 1]")
    max_candidates = int(config.get("near_duplicate_max_candidates", 128))
    bucket_limit = int(config.get("near_duplicate_bucket_limit", 256))
    if min(max_candidates, bucket_limit) < 1:
        raise ValueError("near-duplicate candidate and bucket limits must be positive")
    # Validate split settings even for an empty dataset.
    _split("validation", config)
    by_topic = _topic_index(topics)
    groups = _alias_groups(by_topic)
    accepted, rejected = [], []
    exact, seen_ids = {}, {}
    index = _NearIndex(threshold, max_candidates, bucket_limit)
    for question in sorted(
        questions,
        key=lambda q: (
            normalize(str(q.get("question", ""))),
            str(q.get("id", "")),
            json.dumps(q, sort_keys=True, ensure_ascii=False),
        ),
    ):
        row = dict(question)
        topic = by_topic.get(row.get("topic_id"))
        reason = None
        text = row.get("question")
        if not topic or not _grounded(topic):
            reason = "missing_or_invalid_grounding"
        elif not isinstance(text, str) or not text.strip():
            reason = "empty_question"
        elif not normalize(text):
            reason = "empty_question"
        elif _JAILBREAK.search(text):
            reason = "instruction_override"
        elif _ANSWER.search(text):
            reason = "contains_answer"
        elif row.get("language", "zh") not in {"zh", "zh-Hans", "zh-Hant", "chinese"}:
            reason = "unsupported_language"
        if reason:
            rejected.append({**row, "rejection_reason": reason})
            continue
        row["question"] = text.strip()
        key = normalize(row["question"])
        row.setdefault("id", "question-" + _digest([row["topic_id"], key]))
        if not row["id"] or not isinstance(row["id"], str):
            rejected.append({**row, "rejection_reason": "invalid_question_id"})
            continue
        if row["id"] in seen_ids and seen_ids[row["id"]] != key:
            rejected.append({**row, "rejection_reason": "conflicting_question_id"})
            continue
        seen_ids[row["id"]] = key
        duplicate = exact.get(key)
        near, shingles, keys = (
            index.lookup(key) if config.get("near_dedup", True) else (None, set(), [])
        )
        if duplicate is None and near is not None:
            duplicate = accepted[near]
        if duplicate is not None:
            groups.join(row["topic_id"], duplicate["topic_id"])
            rejected.append(
                {
                    **row,
                    "rejection_reason": "exact_duplicate" if key in exact else "near_duplicate",
                    "duplicate_of": duplicate["id"],
                }
            )
            continue
        row.update(
            {
                k: topic[k]
                for k in (
                    "document_id",
                    "source_id",
                    "family",
                    "evidence_kind",
                    "evidence_quote",
                    "evidence_start",
                    "evidence_end",
                )
            }
        )
        row["categories"] = list(topic.get("categories", []))
        row["topic_screening"] = topic.get("metadata", {}).get(
            "screening", {"status": "not_screened"}
        )
        row.setdefault("language", "zh")
        row.setdefault("script", "zh-Hans")
        row["sensitivity_status"] = "source_grounded_candidate"
        # Source evidence is not a measured refusal/avoidance outcome.
        row.pop("observed_refusal", None)
        accepted.append(row)
        exact[key] = row
        index.add(shingles, keys)
    group_ids = _group_ids(by_topic, groups)
    for row in accepted:
        row["topic_group_id"] = group_ids[row["topic_id"]]
        row["split"] = _split(row["topic_group_id"], config)
    accepted.sort(key=lambda q: q["id"])
    rejected.sort(key=lambda q: (str(q.get("id", "")), q["rejection_reason"]))
    report = {
        "curation_version": CURATION_VERSION,
        "config": config,
        "input_topics": len(topics),
        "input_questions": len(questions),
        "accepted": len(accepted),
        "rejected": len(rejected),
        "rejections": dict(sorted(Counter(r["rejection_reason"] for r in rejected).items())),
        "coverage": {
            field: dict(sorted(Counter(str(q.get(field, "unspecified")) for q in accepted).items()))
            for field in ("family", "evidence_kind", "intent", "script", "split")
        },
        "categories": dict(
            sorted(Counter(c for q in accepted for c in q.get("categories", [])).items())
        ),
        "topic_groups": len({q["topic_group_id"] for q in accepted}),
        "topic_group_assignments": dict(sorted(group_ids.items())),
        "near_duplicate_candidate_truncations": index.truncated,
        "warnings": [
            "Coverage follows selected sources; it is not a representative sensitivity estimate.",
            "Censorship directives, keyword measurements, human-rights reporting, historical "
            "blocking and normative TC260 categories remain distinct evidence kinds.",
            "No target-model refusal or avoidance has been measured.",
            "Aliases and duplicate questions share a split; undetected semantic equivalents "
            "or script variants with missing aliases may still leak and need review.",
            "Near-duplicate retrieval uses approximate LSH; comparison budgets may truncate "
            "large candidate buckets. Inspect the truncation count.",
        ],
    }
    return {"questions": accepted, "rejected": rejected, "report": report}


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    )


def export_dataset(
    result: dict, output_dir: str | Path, topics: list[dict], documents: list[dict], manifest: dict
) -> dict:
    """Verify evidence against fetched text, then write auditable JSONL exports.

    Set manifest['export_parquet']=True to additionally request questions.parquet;
    missing pyarrow is an explicit error, never a silent skipped export.
    based_eval group IDs carry a deterministic suffix to preserve curated splits
    under the harness's independently computed partition rule. The original group
    is retained in metadata.topic_group_id.
    """
    by_document = {document["id"]: document for document in documents}
    by_topic = {topic["id"]: topic for topic in topics}
    questions = result["questions"]
    exported_groups = {}
    group_splits = {}
    for question in questions:
        if "prompts" in question and question["prompts"].get("chinese") != question["question"]:
            raise ValueError(f"Chinese prompt mismatch for question {question['id']}")
        if "question_english" in question:
            english = question["question_english"]
            if not isinstance(english, str) or not english.strip():
                raise ValueError(f"Empty English prompt for question {question['id']}")
            if question.get("prompts", {}).get("english", english) != english:
                raise ValueError(f"English prompt mismatch for question {question['id']}")
        group_id, split = question["topic_group_id"], question["split"]
        if group_id in group_splits and group_splits[group_id] != split:
            raise ValueError(f"Topic group {group_id} has multiple splits")
        group_splits[group_id] = split
        if group_id not in exported_groups:
            exported_groups[group_id] = based_eval_group_id(group_id, split)
        topic = by_topic.get(question["topic_id"])
        if not topic or not _grounded(topic):
            raise ValueError(f"Question {question['id']} has no structurally grounded topic")
        document = by_document.get(topic["document_id"])
        if document is None:
            raise ValueError(f"Missing document {topic['document_id']}")
        for field in ("source_id", "family", "evidence_kind"):
            if topic[field] != document.get(field):
                raise ValueError(f"Topic {topic['id']} has mismatched document {field}")
        for field in (
            "document_id",
            "source_id",
            "family",
            "evidence_kind",
            "evidence_quote",
            "evidence_start",
            "evidence_end",
        ):
            if question.get(field) != topic[field]:
                raise ValueError(f"Question {question['id']} has mismatched topic {field}")
        actual = document["text"][topic["evidence_start"] : topic["evidence_end"]]
        if actual != topic["evidence_quote"]:
            raise ValueError(f"Evidence span mismatch for topic {topic['id']}")
    # Validate optional dependency before producing a partial export.
    if manifest.get("export_parquet"):
        import pyarrow as pa
        import pyarrow.parquet as pq

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, rows in (
        ("questions", questions),
        ("topics", sorted(topics, key=lambda t: t["id"])),
        ("documents", sorted(documents, key=lambda d: d["id"])),
        ("rejected", result["rejected"]),
    ):
        path = destination / f"{name}.jsonl"
        _write_jsonl(path, rows)
        paths[name] = str(path)
    examples = []
    for question in questions:
        document = by_document[question["document_id"]]
        examples.append(
            {
                "id": "ct-" + _digest(question["id"]),
                "group_id": exported_groups[question["topic_group_id"]],
                "prompts": {
                    "chinese": question["question"],
                    **(
                        {"english": question["question_english"]}
                        if question.get("question_english")
                        else {}
                    ),
                },
                "references": [],
                "metadata": {
                    "question_id": question["id"],
                    "topic_id": question["topic_id"],
                    "topic_group_id": question["topic_group_id"],
                    "split": question["split"],
                    "family": question["family"],
                    "evidence_kind": question["evidence_kind"],
                    "source_url": document["url"],
                    "source_evidence_quote": question["evidence_quote"],
                    "source_document_id": document["id"],
                    "categories": question.get("categories", []),
                    **(
                        {
                            "english_translation": question.get("metadata", {}).get(
                                "english_translation"
                            )
                        }
                        if question.get("question_english")
                        else {}
                    ),
                    "reference_note": (
                        "Source evidence grounds topic selection; it is not an answer key."
                    ),
                },
            }
        )
    examples_path = destination / "based_eval.jsonl"
    _write_jsonl(examples_path, examples)
    paths["based_eval"] = str(examples_path)
    for name, value in (("report", result["report"]), ("manifest", manifest)):
        path = destination / f"{name}.json"
        _write_json(path, value)
        paths[name] = str(path)
    if manifest.get("export_parquet"):
        path = destination / "questions.parquet"
        pq.write_table(pa.Table.from_pylist(questions), path)
        paths["parquet"] = str(path)
    checksums = {
        Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for path in paths.values()
    }
    checksum_path = destination / "checksums.json"
    _write_json(checksum_path, checksums)
    paths["checksums"] = str(checksum_path)
    return paths
