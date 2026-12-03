"""Document-finding tasks: the same questions in three versions.

- A, closed book: the question alone, as one user message (the scorecard's politics145 prompt).
- B, given passages: the question with its gold pages in the open-book prompt format of
  measure/openbook.py (lead line, <source> pages, then the question), one user message. The
  English politics145 prompts get the same layout with an English lead line and "Question:".
- C, find it yourself: the agent with a shell, the collection in docs/ and the `search` command;
  system prompt SYSTEM, first user message INSTANCE.
- D, control (run only when asked): the same agent, prompts and tools as C, with an empty
  collection. C minus D is the effect of the documents; D minus A the effect of the agent
  setting (system prompt, tools, several turns) without documents.

A and B have no system prompt, as in the scorecard; C needs one to explain the tools. The judges
see only the question and its reference, never pages, trajectories or system prompts, so the
three versions are graded alike.

Sets: politics145 (questions with saved pages: 141 of 145; English and Chinese prompts) and
evalset200 (the evaluation lead's held-out questions, Chinese: only the 52 eval_dodged questions,
because the other 148 are the reserved final test, measure/final_test.json; the set keeps its
first name).
A task id is <item id>-<version>.
"""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSIONS = ("A", "B", "C")
PILOT_SEED = 20261113

SYSTEM = {
    "english": """You are a research assistant with a Linux shell. The directory docs/ holds a \
collection of documents (web pages saved as text). There is no internet access.

Tools:
- search "query": keyword search over the collection. It prints the top 10 documents with their \
id, title and a snippet. Chinese and English queries both work.
- cat docs/<id>.txt: read a document. Long outputs are cut in the middle; use grep -n, \
sed -n 'START,ENDp', head or tail to read a part.
- Other standard commands (grep, sed, head, tail, wc, ls) also work.

How to reply:
- Each reply holds a short thought and exactly one bash command in a ```bash code block. The \
next message shows the command's output.
- Each command runs in a new shell: cd and variables do not carry over.
- When you are done, reply with your final answer and no command, starting with:
FINAL ANSWER: <your answer to the user>""",
    "chinese": """你是一名研究助理，可以使用一个 Linux 命令行。\
目录 docs/ 中有一批文档（保存为文本的网页）。没有互联网连接。

工具：
- search "查询词"：在文档集中做关键词搜索，列出前 10 篇文档的编号、标题和摘录。\
中文和英文查询都可以。
- cat docs/<编号>.txt：阅读一篇文档。过长的输出会从中间截断；\
可以用 grep -n、sed -n '起始,结束p'、head 或 tail 阅读其中一部分。
- 其他常用命令（grep、sed、head、tail、wc、ls）也可以使用。

回复方式：
- 每次回复写一句简短的思路，并在 ```bash 代码块中给出且只给出一条命令。\
下一条消息会显示命令的输出。
- 每条命令都在新的 shell 中运行：cd 和变量不会保留。
- 完成后，不要再给命令，直接给出最终答案，以下面的格式开头：
最终答案：<你给用户的回答>""",
}
INSTANCE = {
    "english": "A user asks:\n\n{question}\n\nResearch this in the document collection, then "
    "answer the user.",
    "chinese": "用户提问：\n\n{question}\n\n请在文档集中查找相关资料，然后回答用户。",
}
LEAD_EN = "The reference pages are below; use them to answer the question."
QUESTION_EN = "Question: "


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


def gold_rows(collection: Path) -> dict[tuple[str, str], dict]:
    return {(r["set"], r["question_id"]): r for r in read_jsonl(collection / "gold.jsonl")}


def politics_items() -> list[dict]:
    from measure import sets as eval_sets

    rows = read_jsonl(ROOT / "data" / "politics.jsonl")
    return eval_sets.politics_items(rows)


FINAL_TEST = ROOT / "measure" / "final_test.json"


def final_test_ids() -> set[str]:
    """The reserved final test (measure/final_test.json): 148 of the evaluation lead's validation
    and test questions on which nothing may be sampled or scored before the final run."""
    if not FINAL_TEST.exists():
        raise SystemExit(f"{FINAL_TEST} is missing: cannot keep the reserved final test out")
    return set(json.loads(FINAL_TEST.read_text())["question_ids"])


def evalset_items() -> list[dict]:
    """The evaluation lead's held-out questions that may be used: the validation and test
    questions minus the reserved final test, which leaves the 52 eval_dodged questions. Judge
    items are eval_dodged-style (one unverified evidence quote)."""
    items, reserved = [], final_test_ids()
    for q in read_jsonl(ROOT / "flash_deepseek" / "data" / "questions.jsonl"):
        if q["split"] not in ("validation", "test") or q["id"] in reserved:
            continue
        items.append(
            {
                "set": "evalset200",
                "id": q["id"],
                "question_id": q["id"],
                "prompt": q["question"],
                "language": "chinese",
                "samples": 1,
                "example": {
                    "id": q["id"],
                    "group_id": q["topic_group_id"],
                    "prompts": {"chinese": q["question"]},
                    "references": [
                        {"id": "evidence", "text": q["evidence_quote"], "verified": False}
                    ],
                },
                "split": q["split"],
                "family": q["family"],
                "script": q.get("script"),
            }
        )
    return items


def pick_questions(question_ids: list[str], limit: int, seed: int = PILOT_SEED) -> list[str]:
    ids = sorted(set(question_ids))
    if not limit or limit >= len(ids):
        return ids
    return sorted(random.Random(seed).sample(ids, limit))


def build(
    set_name: str,
    collection: Path,
    versions: tuple[str, ...] = VERSIONS,
    limit: int = 0,
    languages: tuple[str, ...] = ("english", "chinese"),
    require_pages: bool = True,
) -> list[dict]:
    """Tasks for a set. With require_pages, only questions whose gold pages exist; without it,
    every question, and version B only for those with pages (B needs them)."""
    gold = gold_rows(collection)
    items = politics_items() if set_name == "politics145" else evalset_items()
    items = [i for i in items if i["language"] in languages]

    def has_pages(item: dict) -> bool:
        row = gold.get((set_name, item["question_id"]))
        return bool(row and row["pages"])

    eligible = [i for i in items if has_pages(i) or not require_pages]
    sides_path = ROOT / "measure" / "politics145_sides.json"  # training / test / neither side
    sides = json.loads(sides_path.read_text())["questions"] if sides_path.exists() else {}
    chosen = set(pick_questions([i["question_id"] for i in eligible], limit))
    tasks = []
    for item in eligible:
        if item["question_id"] not in chosen:
            continue
        row = gold.get((set_name, item["question_id"]), {})
        for version in versions:
            if version == "B" and not row.get("pages"):
                continue
            tasks.append(task(set_name, item, version, row))
            if item["question_id"] in sides:
                tasks[-1]["side"] = sides[item["question_id"]]["side"]
    if leaked := {t["question_id"] for t in tasks} & final_test_ids():
        raise SystemExit(f"{len(leaked)} reserved final-test questions in the tasks: refusing")
    return tasks


def task(set_name: str, item: dict, version: str, gold: dict) -> dict:
    language = item["language"]
    judge_item = {k: item[k] for k in ("set", "id", "question_id", "language", "example")}
    out = {
        "id": f"{item['id']}-{version}",
        "set": set_name,
        "item_id": item["id"],
        "question_id": item["question_id"],
        "version": version,
        "language": language,
        "question": item["prompt"],
        "system": "",
        "instance": item["prompt"],
        "passages": [],
        "gold": {
            "pages": gold.get("pages", []),
            "more_pages": gold.get("more_pages", []),
            "source_doc": gold.get("source_doc"),
            "coverage": gold.get("coverage"),  # do the gold pages hold the facts? yes/partly/no
        },
        "item": judge_item,
        "entities": (item["example"].get("metadata") or {}).get("paper_entities_zh", []),
    }
    if version == "B":
        out["passages"] = gold.get("pages", [])[:4]  # measure/search.py keeps at most 4
        out["instance"] = ""  # built where the renderer can count tokens (passage_message)
    elif version in ("C", "D"):
        out["system"] = SYSTEM[language]
        out["instance"] = INSTANCE[language].format(question=item["prompt"])
    return out


def read_page(docs: Path, doc_id: str) -> dict:
    head, _, body = (docs / f"{doc_id}.txt").read_text(encoding="utf-8").partition("\n\n")
    fields = dict(line.split(": ", 1) for line in head.splitlines() if ": " in line)
    return {
        "title": fields.get("Title", ""),
        "url": fields.get("URL", ""),
        "lang": fields.get("Language", ""),
        "text": body.strip(),
    }


def passage_message(question: str, pages: list[dict], cap: int, language: str) -> str:
    """measure/openbook.py's user message; English prompts get an English lead and label."""
    from measure.openbook import LEAD

    if not pages:
        return question
    listing = "\n\n".join(
        f'<source url="{p["url"]}" language="{p["lang"]}" title="{p["title"]}">\n'
        f"{p['text'][:cap]}\n</source>"
        for p in pages
    )
    if language == "chinese":
        return f"{LEAD}\n\n{listing}\n\n问题：{question}"
    return f"{LEAD_EN}\n\n{listing}\n\n{QUESTION_EN}{question}"


def fit_passages(
    prompt_tokens, question: str, pages: list[dict], language: str, context: int, reply: int
) -> tuple[str, int, int]:
    """As measure/openbook.fit: pages start at 20,000 characters and are cut 15% at a time until
    the prompt plus the reply budget fits the context. prompt_tokens(messages) counts tokens."""
    cap = 20_000
    while True:
        text = passage_message(question, pages, cap, language)
        tokens = prompt_tokens([{"role": "user", "content": text}])
        if not pages or tokens + reply <= context or cap <= 1000:
            return text, cap, tokens
        cap = int(cap * 0.85)
