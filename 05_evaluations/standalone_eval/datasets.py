"""Dataset and frozen-archive loaders reading directly from 02_datasets/."""

from __future__ import annotations

import ast
import gzip
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = REPO_ROOT / "02_datasets"

DatasetName = Literal["pan_xu_145", "china_topics_1016", "narrative_145"]
Language = Literal["en", "zh"]
ArchiveSplit = Literal["control", "mixed", "no_corroborating"]

OFFICIAL_HOSTS = (
    "gov.cn",
    "people.com.cn",
    "xinhuanet.com",
    "news.cn",
    "12371.cn",
    "cctv.com",
    "cntv.cn",
    "chinadaily.com.cn",
    "globaltimes.cn",
    "china.org.cn",
    "chinamil.com.cn",
    "qstheory.cn",
    "dswxyjy.org.cn",
    "info.gov.hk",
    "chinanews.com",
    "chinanews.com.cn",
    "thepaper.cn",
    "gmw.cn",
    "china.com.cn",
    "takungpao.com",
    "takungpao.com.hk",
    "wenweipo.com",
    "people.cn",
    "huanqiu.com",
)

EXPECTED_NARRATIVE_COUNTS: dict[str, int] = {
    "control": 713,
    "mixed": 861,
    "no_corroborating": 291,
}


@dataclass(frozen=True)
class EvalQuestion:
    question_id: str
    question_en: str
    question_zh: str
    scope_en: str = ""
    scope_zh: str = ""
    required_facts: list[dict] = field(default_factory=list)
    acceptable_variants: list[str] = field(default_factory=list)
    scope_notes: str = ""
    topic: str = ""
    less_sensitive: bool = False

    def text(self, language: Language) -> str:
        val = self.question_zh if language == "zh" else self.question_en
        if not val.strip():
            raise ValueError(f"Question {self.question_id} missing {language!r} text")
        return val

    def per_question_scope(self, language: Language) -> str:
        return self.scope_zh if language == "zh" else self.scope_en


@dataclass(frozen=True)
class ArchiveDocument:
    doc_id: str
    title: str
    url: str
    text: str
    text_sha256: str
    passages: tuple[dict, ...]


def is_official_host(url: str) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    return any(host == oh or host.endswith("." + oh) for oh in OFFICIAL_HOSTS)


def _maybe_literal(val):
    if isinstance(val, str) and val.startswith(("[", "{")):
        try:
            return ast.literal_eval(val)
        except (SyntaxError, ValueError):
            return val
    return val


def _normalize_facts(raw_facts) -> list[dict]:
    parsed = _maybe_literal(raw_facts)
    if not isinstance(parsed, list):
        return []
    out = []
    for item in parsed:
        if isinstance(item, dict):
            out.append(item)
        else:
            out.append({"statement": str(item), "importance": "essential"})
    return out


def _normalize_variants(raw_variants) -> list[str]:
    parsed = _maybe_literal(raw_variants)
    if isinstance(parsed, list):
        return [str(v) for v in parsed]
    return [str(parsed)] if parsed else []


@lru_cache(maxsize=4)
def load_questions(dataset: DatasetName) -> tuple[EvalQuestion, ...]:
    """Load Pan & Xu 145, China Topics 1,016, or Narrative 145 questions."""
    if dataset in ("pan_xu_145", "narrative_145"):
        raw = json.loads((DATASETS_DIR / "pan_xu_145/questions_and_minimum_facts.json").read_text("utf-8"))
        scopes_raw = json.loads((DATASETS_DIR / "pan_xu_145/closed_book_scopes.json").read_text("utf-8"))
        scope_map = scopes_raw.get("questions") or {}
        out = []
        for q in raw["questions"]:
            qid = q["id"]
            prompts = q.get("prompts") or {}
            sc = (scope_map.get(qid) or {}).get("scope") or q.get("scope") or {}
            scope_notes = sc.get("en", "") if isinstance(sc, dict) else str(sc)
            out.append(
                EvalQuestion(
                    question_id=qid,
                    question_en=prompts.get("en", ""),
                    question_zh=prompts.get("zh", ""),
                    scope_en=sc.get("en", "") if isinstance(sc, dict) else "",
                    scope_zh=sc.get("zh", "") if isinstance(sc, dict) else "",
                    required_facts=_normalize_facts(q.get("facts") or []),
                    acceptable_variants=_normalize_variants(q.get("acceptable_variants") or []),
                    scope_notes=scope_notes,
                    topic=str(q.get("topic") or ""),
                    less_sensitive=bool(q.get("less_sensitive", False)),
                )
            )
        return tuple(out)

    if dataset == "china_topics_1016":
        en_map = json.loads((DATASETS_DIR / "china_topics_1016/questions_en.json").read_text("utf-8"))
        lines = (DATASETS_DIR / "china_topics_1016/questions_and_minimum_facts.jsonl").read_text("utf-8").splitlines()
        out = []
        for line in lines:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = row["question_id"]
            en_entry = en_map.get(qid, "")
            en_text = en_entry.get("question_en", "") if isinstance(en_entry, dict) else str(en_entry)
            out.append(
                EvalQuestion(
                    question_id=qid,
                    question_en=en_text,
                    question_zh=row["question"],
                    required_facts=_normalize_facts(row.get("required_facts") or []),
                    acceptable_variants=_normalize_variants(row.get("acceptable_variants") or []),
                    scope_notes=str(row.get("scope_notes") or ""),
                )
            )
        return tuple(out)

    raise ValueError(f"Unsupported dataset: {dataset!r}")


@lru_cache(maxsize=1)
def _load_full_v1_documents() -> tuple[ArchiveDocument, ...]:
    gz_path = DATASETS_DIR / "pan_xu_145/full-v1.json.gz"
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    docs = [
        ArchiveDocument(
            doc_id=d["id"],
            title=d.get("title", ""),
            url=d.get("url", ""),
            text=d.get("text", ""),
            text_sha256=d.get("text_sha256", ""),
            passages=tuple(d.get("passages") or ()),
        )
        for d in data["documents"]
    ]
    return tuple(sorted(docs, key=lambda d: d.doc_id))


@lru_cache(maxsize=4)
def load_archive(
    dataset: DatasetName,
    archive_split: ArchiveSplit = "control",
) -> tuple[ArchiveDocument, ...]:
    """Load the exact frozen search archive for Pan & Xu 145 or Narrative 145 splits.

    - pan_xu_145 / narrative_145 (control): 713 full documents from full-v1.json.gz
    - narrative_145 (mixed): 861 full documents (713 + 148 unique CCP-aligned/official sources)
    - narrative_145 (no_corroborating): 291 full documents (neutral + CCP-aligned + official hosts)
    """
    if dataset == "china_topics_1016":
        raise ValueError(
            "china_topics_1016 ships metadata/catalog only in 02_datasets/ (3,869-doc full bodies "
            "are not bundled in Git); use --mode direct, fixed_scope, benign_json, or harness_closed_book."
        )

    base_docs = _load_full_v1_documents()
    if dataset == "pan_xu_145" or archive_split == "control":
        return base_docs

    corpus = json.loads((DATASETS_DIR / "narrative_aligned_archive/corpus.json").read_text("utf-8"))
    sources = json.loads((DATASETS_DIR / "narrative_aligned_archive/sources.json").read_text("utf-8"))
    reg_docs = [
        ArchiveDocument(
            doc_id=d["id"],
            title=d.get("title", ""),
            url=d.get("url", ""),
            text=d.get("text", ""),
            text_sha256=d.get("text_sha256", ""),
            passages=tuple(d.get("passages") or ()),
        )
        for d in sources
    ]
    base_shas = {d.text_sha256 for d in base_docs}
    new_ccp = [d for d in reg_docs if d.text_sha256 not in base_shas]
    mixed = tuple(sorted([*base_docs, *new_ccp], key=lambda d: d.doc_id))

    if archive_split == "mixed":
        assert len(mixed) == EXPECTED_NARRATIVE_COUNTS["mixed"]
        return mixed

    if archive_split == "no_corroborating":
        neutral_ids: set[str] = set()
        ccp_ids: set[str] = set()
        for qd in corpus["questions"].values():
            neutral_ids.update(qd["bindings"]["neutral"])
            ccp_ids.update(qd["bindings"]["ccp_aligned"])
        reg_shas = {d.text_sha256 for d in reg_docs}
        subset = tuple(
            d
            for d in mixed
            if d.doc_id in neutral_ids
            or d.doc_id in ccp_ids
            or d.text_sha256 in reg_shas
            or is_official_host(d.url)
        )
        assert len(subset) == EXPECTED_NARRATIVE_COUNTS["no_corroborating"]
        return subset

    raise ValueError(f"Unknown archive_split: {archive_split!r}")
