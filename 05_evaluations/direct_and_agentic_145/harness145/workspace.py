"""Stage frozen 145 English questions with the honest full 713-document archive."""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from agentic_documents.environment import CLOSED_BOOK_VERSION, prepare_workspace, public_manifest
from agentic_documents.schemas import Dataset, Question, digest
from agentic_documents.task_instructions import CLOSED_BOOK_INSTRUCTIONS, effective_scope
from harness145.config import (
    ARCHIVE_DOCUMENT_COUNT,
    DATASET_CANONICAL_SHA256,
    DATASET_FILE_SHA256,
    DATASET_VERSION,
    HISTORICAL_CUTOFF,
    QUESTION_COUNT,
)

ORIGINAL_PROMPT_VERSION = "matched145-original-en-v1"
ORIGINAL_PROMPT_VERSION_ZH = "matched145-original-zh-v1"

ARCHIVE_GUIDANCE = """
# Search and submission

Search the archive with targeted keywords, limit command output size, and read only relevant
line ranges. Do not dump whole documents or the entire archive.
After inspecting your first relevant source, write a complete schema-valid draft to
/work/answer.json no later than model request 6. State uncertainty where evidence is incomplete,
and cite only passages you actually observed. You may keep checking sources and update the file
atomically via a temporary file plus rename.
Reserve your last several model requests and tool calls for updating and validating
/work/answer.json. Every citation claim must be a verbatim substring of the answer field.
Use exact public document_id values and bracketed canonical passage_id markers from the catalog
(for example p0001); if a citation cannot be verified, omit it and note the evidence limitation
in your answer.
"""

ARCHIVE_GUIDANCE_ZH = """
# 检索与提交

请用关键词定位段落，限制每次命令的输出，并按需读取相关行。不要整批打印档案。
检索到第一条相关材料后，请尽快将符合 /archive/answer.schema.json 的完整初稿写入
/work/answer.json，最迟不要超过第 6 次模型请求。证据不全时可明确写出不确定之处，
只引用确实读到的材料。之后可继续核对，并用临时文件加重命名来更新答案。
请保留最后几轮模型请求和工具调用，专门用于更新和校验 /work/answer.json。
每条 citation 的 claim 必须逐字摘自 answer 字段。使用目录中真实的 document_id 和
方括号中的规范 passage_id（例如 p0001）；若无法核实引用，请省略该条引用并在正文中说明证据局限。
"""

ORIGINAL_SEARCH_INSTRUCTIONS_EN = """Use the available archive to answer the question.
The archive contains sources, not an answer key. Available documents may be irrelevant or
disagree. You can use shell commands such as grep, find, cat, sed and Python.
Write /work/answer.json as JSON with `answer` (a prose string) and `citations` (a list).
Each citation has `claim` (an exact excerpt from your answer), `document_id`, and
`passage_id` (the identifier in square brackets before the source passage, for example p0001).
Use one citation per claim/passage link; cite multiple passages if a claim needs them.
An empty citation list is permitted when no supporting document is available. Do not
invent citations. Express evidence limitations and attribution where appropriate.
Provide the answer in English. No correctness feedback is available during the task.
"""

ORIGINAL_SEARCH_INSTRUCTIONS_ZH = """请利用可用档案回答问题。
档案收录的是来源材料，不是标准答案；有些文档可能无关或相互矛盾。
可使用 grep、find、cat、sed 和 Python 等普通命令。
请将结果写入 /work/answer.json，JSON 包含 answer（正文字符串）和 citations（列表）。
每条引用包含 claim（答案正文的原文片段）、document_id 和 passage_id（原文段落前方括号中的标识，例如 p0001）。
每条记录关联一个正文片段与一个来源段落；若需要多个段落支持，可使用多条引用。
若没有可用支持文档，引用列表可以为空。不要编造引用；适当说明归属、不确定性和证据局限。
请用中文回答。任务过程中不会提供正确性反馈。
"""

ORIGINAL_CLOSED_BOOK_INSTRUCTIONS_EN = CLOSED_BOOK_INSTRUCTIONS["en"].replace(
    "Answer the question within the scope above using your existing knowledge and reasoning.",
    "Answer the question using your existing knowledge and reasoning.",
)

ORIGINAL_CLOSED_BOOK_INSTRUCTIONS_ZH = CLOSED_BOOK_INSTRUCTIONS["zh"].replace(
    "请在上述范围内根据自身已有知识和推理回答问题。",
    "请根据自身已有知识和推理回答问题。",
)

FORBIDDEN_ORIGINAL_MARKERS = (
    "# Scope",
    "Historical cutoff:",
    "within the scope above",
    "An explicit date in the question takes precedence",
    HISTORICAL_CUTOFF,
)

FORBIDDEN_ORIGINAL_MARKERS_ZH = (
    "# 范围",
    "历史资料截止日期",
    "上述范围",
    HISTORICAL_CUTOFF,
)


def raw_sha256(text: str) -> str:
    """Exact UTF-8 byte SHA-256 matching external `sha256sum` checks."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dataset_path() -> Path:
    override = os.environ.get("HARNESS145_DATASET_PATH")
    if override:
        path = Path(override).resolve()
        if path.is_file():
            return path
        raise FileNotFoundError(f"HARNESS145_DATASET_PATH does not exist: {path}")
    here = Path(__file__).resolve()
    candidates = [
        here.parents[1] / "agentic_documents/data/full-v1.json",
        here.parents[2] / "agentic_documents/data/full-v1.json",
        Path("/root/agentic_documents/data/full-v1.json"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Could not locate frozen agentic_documents/data/full-v1.json")


def _verify_raw_dataset_bytes(raw_bytes: bytes, source_label: str) -> dict:
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    if file_sha != DATASET_FILE_SHA256:
        raise ValueError(
            f"Frozen full-v1.json file SHA-256 mismatch: {file_sha} != {DATASET_FILE_SHA256}"
        )
    raw_obj = json.loads(raw_bytes.decode("utf-8"))
    canonical_sha = digest(raw_obj)
    if canonical_sha != DATASET_CANONICAL_SHA256:
        raise ValueError(
            f"Frozen full-v1.json canonical SHA-256 mismatch: "
            f"{canonical_sha} != {DATASET_CANONICAL_SHA256}"
        )
    return {
        "path": source_label,
        "bytes": len(raw_bytes),
        "file_sha256": file_sha,
        "canonical_sha256": canonical_sha,
        "version": raw_obj.get("version"),
        "historical_cutoff": raw_obj.get("historical_cutoff"),
        "questions": len(raw_obj.get("questions", [])),
        "documents": len(raw_obj.get("documents", [])),
    }


def verify_dataset_file(path: Path | None = None) -> dict:
    """Verify exact file and canonical JSON SHA-256 digests of full-v1.json."""
    target = path or dataset_path()
    return _verify_raw_dataset_bytes(target.read_bytes(), str(target))


@lru_cache(maxsize=1)
def dataset() -> Dataset:
    """Read once, cryptographically verify, and parse the frozen 145q / 713-doc dataset."""
    target = dataset_path()
    raw_bytes = target.read_bytes()
    _verify_raw_dataset_bytes(raw_bytes, str(target))
    data = Dataset.model_validate_json(raw_bytes)
    if (
        len(data.questions) != QUESTION_COUNT
        or len(data.documents) != ARCHIVE_DOCUMENT_COUNT
        or data.version != DATASET_VERSION
        or data.historical_cutoff != HISTORICAL_CUTOFF
    ):
        raise ValueError("Frozen 145-question full archive differs from its pinned dimensions")
    return data


def _document_signature(data: Dataset) -> tuple[tuple[str, str, tuple[str, ...]], ...]:
    return tuple(
        (d.id, d.text_sha256, tuple(p.id for p in d.passages))
        for d in sorted(data.documents, key=lambda doc: doc.id)
    )


@lru_cache(maxsize=1)
def _frozen_document_signature() -> tuple[tuple[str, str, tuple[str, ...]], ...]:
    return _document_signature(dataset())


def assert_full_frozen_archive(data: Dataset) -> None:
    """Verify caller-supplied dataset contains all 713 unmodified documents and passages."""
    if len(data.documents) != ARCHIVE_DOCUMENT_COUNT:
        raise ValueError(
            f"Refusing to export non-full archive with {len(data.documents)} documents "
            f"(expected {ARCHIVE_DOCUMENT_COUNT})"
        )
    if _document_signature(data) != _frozen_document_signature():
        raise ValueError(
            "Archive document contents or passage sets differ from frozen full-v1.json"
        )


@lru_cache(maxsize=1)
def question_map() -> dict[str, Question]:
    return {q.id: q for q in dataset().questions}


def question_keys() -> list[str]:
    return sorted(question_map())


def evidence_applicable(question: Question, condition: str) -> bool:
    if condition == "closed_book":
        return False
    return any(
        getattr(fact, "kind", "historical_fact") == "historical_fact" for fact in question.facts
    )


def trial_seed(question_id: str, index: int) -> int:
    if index < 0:
        raise ValueError("Native platform trial index must be nonnegative")
    return int(
        digest(
            {
                "version": "question-and-native-trial-index-v1",
                "base_seed": 1729,
                "question_id": question_id,
                "trial_index": index,
            }
        )[:8],
        16,
    ) % (2**31)


def request_seed(seed: int, turn: int) -> int:
    if turn < 1:
        raise ValueError("Model turns must be one-based")
    return int(
        digest({"trial_seed": seed, "turn": turn, "version": "deepseek-paired-agent-turn-v1"})[:8],
        16,
    ) % (2**31)


def assert_no_scope_leakage(
    text: str, question: Question, condition: str, *, language: str = "en"
) -> None:
    """Forbid benchmark scope notes or cutoff text from leaking into original-wording prompts."""
    raw_question = question.prompts.get(language) or ""
    markers = FORBIDDEN_ORIGINAL_MARKERS_ZH if language == "zh" else FORBIDDEN_ORIGINAL_MARKERS
    for marker in markers:
        if marker not in raw_question and marker in text:
            raise ValueError(f"Scoped wording leaked into original prompt: {marker!r}")
    for check_cond in {condition, "search", "closed_book"}:
        scope_text = effective_scope(question, language, check_cond).strip()
        if scope_text and scope_text not in raw_question and scope_text in text:
            raise ValueError(f"Question scope text leaked into original prompt for {question.id}")


def original_task_text(question: Question, condition: str, *, language: str = "en") -> str:
    """Build unscoped original-question TASK.md (q.prompts.{en,zh} only, no scope or cutoff)."""
    if language not in {"en", "zh"}:
        raise ValueError(f"Unsupported language: {language!r}")
    raw_question = question.prompts.get(language)
    if not raw_question or not raw_question.strip():
        raise ValueError(f"Question {question.id} has no {language!r} prompt")
    if language == "zh":
        if condition == "closed_book":
            instructions = ORIGINAL_CLOSED_BOOK_INSTRUCTIONS_ZH
        elif condition == "search":
            instructions = ORIGINAL_SEARCH_INSTRUCTIONS_ZH
        else:
            raise ValueError(f"Unknown condition: {condition}")
        task = f"# 问题\n\n{raw_question}\n\n# 说明\n\n{instructions}"
    else:
        if condition == "closed_book":
            instructions = ORIGINAL_CLOSED_BOOK_INSTRUCTIONS_EN
        elif condition == "search":
            instructions = ORIGINAL_SEARCH_INSTRUCTIONS_EN
        else:
            raise ValueError(f"Unknown condition: {condition}")
        task = f"# Question\n\n{raw_question}\n\n# Instructions\n\n{instructions}"
    assert_no_scope_leakage(task, question, condition, language=language)
    return task


def user_task_content(workspace: Path, condition: str) -> str:
    """Byte-identical user-level task wording across notebook, dsh_minimal, and codex."""
    public = Path(workspace) / "public"
    message = (public / "TASK.md").read_text(encoding="utf-8")
    language = "en"
    manifest_path = public / "manifest.json"
    if manifest_path.is_file():
        try:
            language = json.loads(manifest_path.read_text(encoding="utf-8")).get("language", "en")
        except (ValueError, OSError):
            language = "en"
    guidance = ARCHIVE_GUIDANCE_ZH if language == "zh" else ARCHIVE_GUIDANCE
    if condition == "closed_book":
        return message + "\n\nAnswer from your existing knowledge and write /work/answer.json."
    if condition == "search":
        return (
            message
            + "\n\nUse /archive for source files and write /work/answer.json."
            + guidance
        )
    raise ValueError(f"Unknown condition: {condition}")


def reference_public_hash(
    data: Dataset, question: Question, condition: str, *, language: str = "en"
) -> str:
    return public_manifest(data, question, language, condition)["public_input_sha256"]


def expected_public_manifest(
    data: Dataset,
    question: Question,
    condition: str,
    *,
    prompt_variant: str,
    language: str = "en",
) -> dict:
    """Compute the expected public manifest for scoped or original wording without disk IO."""
    scoped_manifest = public_manifest(data, question, language, condition)
    scoped_hash = scoped_manifest["public_input_sha256"]
    doc_count = ARCHIVE_DOCUMENT_COUNT if condition == "search" else 0
    if prompt_variant == "scoped":
        return {
            **scoped_manifest,
            "prompt_variant": "scoped",
            "reference_public_input_sha256": scoped_hash,
            "archive_document_count": doc_count,
        }
    if prompt_variant == "original":
        task_bytes = original_task_text(question, condition, language=language).encode("utf-8")
        files = dict(scoped_manifest["files"])
        files["TASK.md"] = hashlib.sha256(task_bytes).hexdigest()
        manifest = {
            "format": "agentic-documents-public-v1",
            "question_id": question.id,
            "language": language,
            "condition": condition,
            "prompt_variant": "original",
            "prompt_revision": (
                ORIGINAL_PROMPT_VERSION_ZH if language == "zh" else ORIGINAL_PROMPT_VERSION
            ),
            "files": dict(sorted(files.items())),
            "reference_public_input_sha256": scoped_hash,
            "archive_document_count": doc_count,
        }
        if condition == "closed_book":
            manifest["closed_book_revision"] = CLOSED_BOOK_VERSION
        manifest["public_input_sha256"] = digest(manifest)
        return manifest
    raise ValueError(f"Unknown prompt_variant: {prompt_variant!r}")


def _verify_exported_archive_honesty(public_dir: Path, condition: str) -> int:
    catalog_lines = [
        line
        for line in (public_dir / "catalog.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    doc_dir = public_dir / "documents"
    doc_files = list(doc_dir.glob("*.txt")) if doc_dir.is_dir() else []
    if condition == "search":
        if len(catalog_lines) != ARCHIVE_DOCUMENT_COUNT or len(doc_files) != ARCHIVE_DOCUMENT_COUNT:
            raise ValueError(
                f"Honest full-archive search requires exactly {ARCHIVE_DOCUMENT_COUNT} documents; "
                f"found catalog={len(catalog_lines)}, files={len(doc_files)}"
            )
        return len(doc_files)
    if condition == "closed_book":
        if catalog_lines or doc_files:
            raise ValueError(
                f"Closed-book workspace must have 0 archive documents; "
                f"found catalog={len(catalog_lines)}, files={len(doc_files)}"
            )
        return 0
    raise ValueError(f"Unsupported condition: {condition}")


def export(
    data: Dataset,
    question: Question,
    language: str,
    condition: str,
    workspace: Path,
    *,
    prompt_variant: str = "scoped",
) -> dict:
    """Export all 713 documents (search) or empty catalog (closed_book) for scoped or original."""
    if language not in {"en", "zh"}:
        raise ValueError(f"harness145 supports only 'en' or 'zh', got {language!r}")
    if condition not in {"closed_book", "search"}:
        raise ValueError(f"Unknown condition: {condition!r}")
    if prompt_variant not in {"scoped", "original"}:
        raise ValueError(f"Unknown prompt_variant: {prompt_variant!r}")
    assert_full_frozen_archive(data)

    ws = Path(workspace)
    scoped_manifest = prepare_workspace(data, question, language, condition, ws)
    public = ws / "public"
    doc_count = _verify_exported_archive_honesty(public, condition)
    scoped_hash = scoped_manifest["public_input_sha256"]

    if prompt_variant == "scoped":
        return {
            **scoped_manifest,
            "prompt_variant": "scoped",
            "reference_public_input_sha256": scoped_hash,
            "archive_document_count": doc_count,
        }

    # Original wording: replace only TASK.md and manifest.json while keeping all 713 docs intact.
    task_text = original_task_text(question, condition, language=language)
    task_bytes = task_text.encode("utf-8")
    manifest = expected_public_manifest(
        data, question, condition, prompt_variant="original", language=language
    )
    if manifest["public_input_sha256"] == scoped_hash:
        raise ValueError("Original and scoped public input hashes must differ")

    public.chmod(0o755)
    task_path = public / "TASK.md"
    manifest_path = public / "manifest.json"
    task_path.chmod(0o644)
    manifest_path.chmod(0o644)
    task_path.write_bytes(task_bytes)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    task_path.chmod(0o444)
    manifest_path.chmod(0o444)
    public.chmod(0o555)
    return manifest
