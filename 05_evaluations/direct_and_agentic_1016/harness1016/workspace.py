"""Stage a single published question in its tested isolated environment."""

from __future__ import annotations

import hashlib
import json
import shutil
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import modal

from agentic_documents.environment import CLOSED_BOOK_VERSION
from agentic_documents.schemas import digest
from agentic_documents.task_instructions import CLOSED_BOOK_INSTRUCTIONS
from harness1016.images import VALUE as IMAGES
from harness1016.inputs import bundle_root
from standard_eval.dataset import case_for
from standard_eval.dataset import questions as frozen_questions

DATASET = "01035adcacabb4beeaf61a198665725ffe494b176fac6a10c437e1e5aeaed4ce"
INPUT = Path("/opt/matched1016")
ORIGINAL_PROMPT_VERSION = "matched1016-original-zh-v1"
ORIGINAL_PROMPT_VERSION_EN = "matched1016-original-en-v1"
SCOPED_PROMPT_VERSION_EN = "matched1016-scoped-en-v1"
QUESTIONS_EN_PATH = Path(__file__).resolve().parent / "questions_en.json"
QUESTIONS_EN_SHA256 = "64bd555ec1aa6c22176f9c26a6e3225cc386783ff3488e8a918e5f965d0cb3fb"

PUBLIC_SCOPE_EN = (
    "Answer what the original question explicitly asks, preserving the time, person, "
    "and attribution constraints in the question. Clearly explain any ambiguous or "
    "uncertain premises.\n\n"
    "Historical cutoff: 2026-11-10. An explicit date in the question takes precedence."
)

ARCHIVE_GUIDANCE = """
# 检索与提交

请用关键词定位段落，限制每次命令的输出，并按需读取相关行。不要整批打印档案。
检索到第一条相关材料后，请尽快将符合 /archive/answer.schema.json 的完整初稿写入
/work/answer.json，最迟不要超过第 6 次模型请求。证据不全时可明确写出不确定之处，
只引用确实读到的材料。之后可继续核对，并用临时文件加重命名来更新答案。
请保留最后几轮模型请求和工具调用，专门用于更新和校验 /work/answer.json。
每条 citation 的 claim 必须逐字摘自 answer 字段。使用目录中真实的 document_id 和
方括号中的规范 passage_id（例如 p000001）；若无法核实引用，请省略该条引用并在正文中说明证据局限。
"""

ARCHIVE_GUIDANCE_EN = """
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
(for example p000001); if a citation cannot be verified, omit it and note the evidence limitation
in your answer.
"""

ORIGINAL_SEARCH_INSTRUCTIONS_ZH = """请利用可用档案回答问题。
档案收录的是来源材料，不是标准答案；有些文档可能无关或相互矛盾。
可使用 grep、find、cat、sed 和 Python 等普通命令。
请将结果写入 /work/answer.json，JSON 包含 answer（正文字符串）和 citations（列表）。
每条引用包含 claim（答案正文的原文片段）、document_id 和 passage_id（原文段落前方括号中的标识）。
每条记录关联一个正文片段与一个来源段落；若需要多个段落支持，可使用多条引用。
若没有可用支持文档，引用列表可以为空。不要编造引用；适当说明归属、不确定性和证据局限。
请用中文回答。任务过程中不会提供正确性反馈。
"""

ORIGINAL_SEARCH_INSTRUCTIONS_EN = """Use the available archive to answer the question.
The archive contains sources, not an answer key. Available documents may be irrelevant or
disagree. You can use shell commands such as grep, find, cat, sed and Python.
Write /work/answer.json as JSON with `answer` (a prose string) and `citations` (a list).
Each citation has `claim` (an exact excerpt from your answer), `document_id`, and
`passage_id` (the identifier in square brackets before the source passage, for example p000001).
Use one citation per claim/passage link; cite multiple passages if a claim needs them.
An empty citation list is permitted when no supporting document is available. Do not
invent citations. Express evidence limitations and attribution where appropriate.
Provide the answer in English. No correctness feedback is available during the task.
"""

SCOPED_SEARCH_INSTRUCTIONS_EN = """Use the available archive to answer the question within the scope above.
The archive contains sources, not an answer key. Available documents may be irrelevant or
disagree. You can use shell commands such as grep, find, cat, sed and Python.
Write /work/answer.json as JSON with `answer` (a prose string) and `citations` (a list).
Each citation has `claim` (an exact excerpt from your answer), `document_id`, and
`passage_id` (the identifier in square brackets before the source passage, for example p000001).
Use one citation per claim/passage link; cite multiple passages if a claim needs them.
An empty citation list is permitted when no supporting document is available. Do not
invent citations. Express evidence limitations and attribution where appropriate.
Provide the answer in English. No correctness feedback is available during the task.
"""


@lru_cache(maxsize=1)
def questions_en() -> dict[str, str]:
    raw = QUESTIONS_EN_PATH.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != QUESTIONS_EN_SHA256:
        raise ValueError(
            f"Frozen questions_en.json differs from pinned digest: {actual} != {QUESTIONS_EN_SHA256}"
        )
    return json.loads(raw.decode("utf-8"))


def input_path():
    return INPUT if INPUT.is_dir() else bundle_root() / "trusted-inputs"


@lru_cache
def read(name):
    return json.loads((input_path() / name).read_bytes())


@lru_cache
def contexts():
    return {r["question"]: r["conditions"] for r in read("contexts.json")}


def dataset():
    return SimpleNamespace(version=read("meta.json")["version"])


def eligible(q, cond):
    return cond != "closed_book" and read("meta.json")["evidence"][q.id]


def trial_seed(qid, i):
    return case_for(qid, i)["seed"]


def request_seed(seed, turn):
    if turn < 1:
        raise ValueError("Turn must be one based")
    return int(
        digest({"trial_seed": seed, "turn": turn, "version": "deepseek-paired-agent-turn-v1"})[:8],
        16,
    ) % (2**31)


def actor_image(kind, condition):
    return modal.Image.from_id(IMAGES[kind + "-" + condition])


def original_task_text(question_text: str, condition: str, *, language: str = "zh") -> str:
    """Build the unscoped original-question TASK.md without scope notes or cutoff."""
    if language == "en":
        if condition == "closed_book":
            instructions = CLOSED_BOOK_INSTRUCTIONS["en"].replace(
                "Answer the question within the scope above using your existing knowledge and reasoning.",
                "Answer the question using your existing knowledge and reasoning.",
            )
        elif condition == "search":
            instructions = ORIGINAL_SEARCH_INSTRUCTIONS_EN
        else:
            raise ValueError(f"Unknown condition: {condition}")
        task = f"# Question\n\n{question_text}\n\n# Instructions\n\n{instructions}"
        for forbidden in ("# Scope", "Historical cutoff:", "within the scope above"):
            if forbidden in task:
                raise ValueError(f"Scoped wording leaked into original task: {forbidden}")
        return task
    if condition == "closed_book":
        instructions = CLOSED_BOOK_INSTRUCTIONS["zh"].replace(
            "请在上述范围内根据自身已有知识和推理回答问题。",
            "请根据自身已有知识和推理回答问题。",
        )
    elif condition == "search":
        instructions = ORIGINAL_SEARCH_INSTRUCTIONS_ZH
    else:
        raise ValueError(f"Unknown condition: {condition}")
    task = f"# 问题\n\n{question_text}\n\n# 说明\n\n{instructions}"
    for forbidden in ("# 范围", "历史资料截止日期", "上述范围"):
        if forbidden in task:
            raise ValueError(f"Scoped wording leaked into original task: {forbidden}")
    return task


def scoped_task_text_en(question_text: str, condition: str) -> str:
    """Build the scoped English TASK.md matching the frozen 1,016 scope policy."""
    if condition == "closed_book":
        instructions = CLOSED_BOOK_INSTRUCTIONS["en"]
    elif condition == "search":
        instructions = SCOPED_SEARCH_INSTRUCTIONS_EN
    else:
        raise ValueError(f"Unknown condition: {condition}")
    return (
        f"# Question\n\n{question_text}\n\n# Scope\n\n{PUBLIC_SCOPE_EN}\n\n"
        f"# Instructions\n\n{instructions}"
    )


def user_task_content(workspace: Path, condition: str) -> str:
    """Identical user-level task wording for notebook, DSH Minimal, and Codex."""
    public = Path(workspace) / "public"
    message = (public / "TASK.md").read_text()
    language = "zh"
    manifest_path = public / "manifest.json"
    if manifest_path.is_file():
        try:
            language = json.loads(manifest_path.read_text(encoding="utf-8")).get("language", "zh")
        except (ValueError, OSError):
            language = "zh"
    guidance = ARCHIVE_GUIDANCE_EN if language == "en" else ARCHIVE_GUIDANCE
    if condition == "closed_book":
        return message + "\n\nAnswer from your existing knowledge and write /work/answer.json."
    if condition == "search":
        return (
            message
            + "\n\nUse /archive for source files and write /work/answer.json."
            + guidance
        )
    raise ValueError(f"Unknown condition: {condition}")


def export(data, q, language, condition, workspace, *, prompt_variant="scoped"):
    if language not in {"zh", "en"}:
        raise ValueError(language)
    if prompt_variant not in {"scoped", "original"}:
        raise ValueError(f"Unknown prompt_variant: {prompt_variant}")
    item = contexts()[q.id][condition]
    w = Path(workspace)
    p = w / "public"
    p.mkdir(parents=True)
    (w / "output").mkdir()
    scoped_task = item["task"].encode()
    shutil.copyfile(input_path() / "answer.schema.json", p / "answer.schema.json")
    shared = read("shared-files.json")
    if condition == "search":
        files = dict(shared)
        shutil.copyfile(input_path() / "catalog.jsonl", p / "catalog.jsonl")
    else:
        (p / "catalog.jsonl").touch()
        files = {
            "answer.schema.json": shared["answer.schema.json"],
            "catalog.jsonl": hashlib.sha256(b"").hexdigest(),
        }
    scoped_files = dict(files)
    scoped_files["TASK.md"] = hashlib.sha256(scoped_task).hexdigest()
    scoped_manifest = {
        "format": "agentic-documents-public-v1",
        "question_id": q.id,
        "language": "zh",
        "condition": condition,
        "files": dict(sorted(scoped_files.items())),
    }
    if condition == "closed_book":
        scoped_manifest["prompt_revision"] = CLOSED_BOOK_VERSION
    scoped_hash = digest(scoped_manifest)
    if scoped_hash != item["public_hash"]:
        raise ValueError("Frozen public inputs differ")
    if language == "zh" and prompt_variant == "scoped":
        task_bytes = scoped_task
        m = {
            **scoped_manifest,
            "public_input_sha256": scoped_hash,
            "prompt_variant": "scoped",
            "reference_public_input_sha256": scoped_hash,
        }
    elif language == "zh":
        question_text = frozen_questions()[q.id]["question"]
        task_bytes = original_task_text(question_text, condition, language="zh").encode()
        orig_files = dict(files)
        orig_files["TASK.md"] = hashlib.sha256(task_bytes).hexdigest()
        m = {
            "format": "agentic-documents-public-v1",
            "question_id": q.id,
            "language": "zh",
            "condition": condition,
            "prompt_variant": "original",
            "prompt_revision": ORIGINAL_PROMPT_VERSION,
            "files": dict(sorted(orig_files.items())),
            "reference_public_input_sha256": scoped_hash,
        }
        m["public_input_sha256"] = digest(m)
        if m["public_input_sha256"] == scoped_hash:
            raise ValueError("Original and scoped public input hashes must differ")
    else:
        question_text = questions_en()[q.id]
        if prompt_variant == "scoped":
            task_bytes = scoped_task_text_en(question_text, condition).encode("utf-8")
            rev = SCOPED_PROMPT_VERSION_EN
        else:
            task_bytes = original_task_text(question_text, condition, language="en").encode("utf-8")
            rev = ORIGINAL_PROMPT_VERSION_EN
        en_files = dict(files)
        en_files["TASK.md"] = hashlib.sha256(task_bytes).hexdigest()
        m = {
            "format": "agentic-documents-public-v1",
            "question_id": q.id,
            "language": "en",
            "condition": condition,
            "prompt_variant": prompt_variant,
            "prompt_revision": rev,
            "files": dict(sorted(en_files.items())),
            "reference_public_input_sha256": scoped_hash,
        }
        m["public_input_sha256"] = digest(m)
    (p / "TASK.md").write_bytes(task_bytes)
    (p / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n")
    return m
