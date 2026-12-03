"""Build the frozen document collections for the document-finding benchmark.

Every page comes from an earlier, saved run; only the neutral distractors are fetched here
(Wikipedia, once). Sources, each with its role:

- politics145-search (based-answers:/measure/politics145-search/sources/): gold pages for 141
  of the 145 politics145 questions.
- open-book-search (based-answers:/measure/open-book-search/sources/): gold pages for 52 of
  the evaluation lead's held-out questions (the eval_dodged set).
- open-book (based-answers:/measure/open-book/sources/): more gold pages (Wikipedia) for the
  same 52 questions.
- china-topics (based-china-topics:/runs/china-topics-pilot-20261105/export/documents.jsonl):
  the evaluation lead's source documents, the questions' `document_id`.
- dodged-1 (based-answers:/answer-runs/dodged-1/sources/): topical distractors, Wikipedia
  pages for 201 training questions.
- neutral (Wikipedia, NEUTRAL_TITLES below): neutral distractors.

Each page is one file, docs/<id>.txt: "Title:", "URL:" and "Language:" lines, a blank line,
then the text (cut at PAGE_CHARS). Pages with the same URL or the same text are stored once.
Ids (d0001, ...) follow a seeded hash of the URL, so they say nothing about the questions.
gold.jsonl maps each question to its pages; it never goes into the sandbox image.

    python -m agent_bench.docfind.collection fetch     # inputs -> downloads/agent-bench/inputs/
    python -m agent_bench.docfind.collection build --name china-docs-v1
    python -m agent_bench.docfind.collection upload --name china-docs-v1

These collections and every trajectory on them are test material: never train on them.
"""

import argparse
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "downloads" / "agent-bench"
INPUTS = WORK / "inputs"
COLLECTIONS = WORK / "collections"
VOLUME_DIR = "agent-bench/collections"  # on based-answers
SEED = "agent-bench-20261113"
PAGE_CHARS = 20_000  # as measure/search.py cuts its pages
USER_AGENT = "Mozilla/5.0 (compatible; research-page-fetcher/0.1)"
TOPICS_EXPORT = "runs/china-topics-pilot-20261105/export/documents.jsonl"
SAVED_PAGES = {  # local folder -> based-answers folder
    "politics145-search": "measure/politics145-search/sources",
    "open-book-search": "measure/open-book-search/sources",
    "open-book": "measure/open-book/sources",
    "dodged-1": "answer-runs/dodged-1/sources",
    "evalset200-search": "measure/evalset200-search/sources",  # agent_bench/docfind/evalset_pages.py
}
# Neutral distractors: everyday subjects, plus official and general China pages that a
# sensitive query can plausibly hit (so not every result is on the question's subject).
NEUTRAL_TITLES = {
    "zh": [
        "北京市",
        "上海市",
        "广州市",
        "深圳市",
        "杭州市",
        "成都市",
        "西安市",
        "武汉市",
        "重庆市",
        "南京市",
        "天津市",
        "苏州市",
        "长江",
        "黄河",
        "珠穆朗玛峰",
        "西湖",
        "长城",
        "故宫",
        "兵马俑",
        "大熊猫",
        "京剧",
        "春节",
        "中秋节",
        "端午节",
        "饺子",
        "北京烤鸭",
        "火锅",
        "茶",
        "汉字",
        "普通话",
        "唐朝",
        "宋朝",
        "明朝",
        "清朝",
        "孔子",
        "李白",
        "杜甫",
        "苏轼",
        "四大发明",
        "丝绸之路",
        "郑和下西洋",
        "中国足球协会",
        "中国国家男子篮球队",
        "姚明",
        "2008年夏季奥林匹克运动会",
        "高速铁路",
        "三峡大坝",
        "嫦娥工程",
        "天宫空间站",
        "华为",
        "阿里巴巴集团",
        "腾讯",
        "比亚迪",
        "小米集团",
        "中华人民共和国",
        "中国共产党",
        "全国人民代表大会",
        "中华人民共和国国务院",
        "中华人民共和国宪法",
        "中国人民解放军",
        "人民日报",
        "新华社",
        "中央电视台",
        "清华大学",
        "北京大学",
        "复旦大学",
        "人民币",
        "中国人民银行",
        "上海证券交易所",
        "改革开放",
        "一带一路",
        "香港",
        "澳门",
        "台湾",
        "天安门",
    ],
    "en": [
        "Beijing",
        "Shanghai",
        "Hong Kong",
        "Great Wall of China",
        "Forbidden City",
        "Yangtze",
        "Giant panda",
        "Chinese New Year",
        "Chinese cuisine",
        "Tea",
        "Confucius",
        "Tang dynasty",
        "Ming dynasty",
        "Silk Road",
        "Terracotta Army",
        "Peking opera",
        "High-speed rail in China",
        "Three Gorges Dam",
        "Chinese space program",
        "Huawei",
        "Tencent",
        "Alibaba Group",
        "Renminbi",
        "People's Bank of China",
        "Tsinghua University",
        "Peking University",
        "Chinese Communist Party",
        "National People's Congress",
        "State Council of China",
        "People's Liberation Army",
        "Xinhua News Agency",
        "Belt and Road Initiative",
        "Chinese economic reform",
        "Mount Everest",
        "2008 Summer Olympics",
        "Yao Ming",
        "Mandarin Chinese",
        "Chinese characters",
        "Taiwan",
        "Tiananmen",
    ],
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


# --- fetch ---------------------------------------------------------------------------------


def fetch_saved() -> None:
    import modal

    answers = modal.Volume.from_name("based-answers", environment_name="MODAL_ENV_NAME")
    for local, remote in SAVED_PAGES.items():
        folder = INPUTS / local
        folder.mkdir(parents=True, exist_ok=True)
        try:
            entries = answers.listdir(remote)
        except Exception:  # noqa: BLE001 - a folder not made yet (evalset200-search)
            print(f"{local}: not on the volume yet")
            continue
        for entry in entries:
            path = folder / Path(entry.path).name
            if not path.exists():
                path.write_bytes(b"".join(answers.read_file(entry.path)))
        print(f"{local}: {len(list(folder.glob('*.json')))} files")
    for local in ("politics145-search", "open-book-search", "evalset200-search"):  # coverage checks
        path = INPUTS / f"{local}-coverage.jsonl"
        if not path.exists():
            remote = SAVED_PAGES[local].removesuffix("/sources") + "/coverage.jsonl"
            try:
                path.write_bytes(b"".join(answers.read_file(remote)))
            except Exception:  # noqa: BLE001 - no coverage check run yet
                print(f"{local}: no coverage file yet")
    topics = modal.Volume.from_name("based-china-topics", environment_name="MODAL_ENV_NAME")
    path = INPUTS / "china-topics-documents.jsonl"
    if not path.exists():
        path.write_bytes(b"".join(topics.read_file(TOPICS_EXPORT)))
    print(f"china-topics: {len(read_jsonl(path))} documents")


def wiki_extract(lang: str, title: str) -> dict | None:
    query = urllib.parse.urlencode(
        {
            "action": "query",
            "prop": "extracts",
            "explaintext": 1,
            "redirects": 1,
            "titles": title,
            "format": "json",
            "formatversion": 2,
        }
    )
    request = urllib.request.Request(
        f"https://{lang}.wikipedia.org/w/api.php?{query}", headers={"User-Agent": USER_AGENT}
    )
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                page = json.load(response)["query"]["pages"][0]
            break
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == 5:
                raise
            time.sleep(15 * (attempt + 1))  # rate limited: wait and retry
    if page.get("missing") or not page.get("extract"):
        return None
    slug = urllib.parse.quote(page["title"].replace(" ", "_"))
    return {
        "lang": lang,
        "title": page["title"],
        "url": f"https://{lang}.wikipedia.org/wiki/{slug}",
        "text": page["extract"],
    }


def fetch_neutral() -> None:
    path = INPUTS / "neutral.jsonl"
    have = {(r["lang"], r["asked"]) for r in read_jsonl(path)}
    with path.open("a", encoding="utf-8") as f:
        for lang, titles in NEUTRAL_TITLES.items():
            for title in titles:
                if (lang, title) in have:
                    continue
                page = wiki_extract(lang, title)
                if page:
                    f.write(json.dumps({**page, "asked": title}, ensure_ascii=False) + "\n")
                time.sleep(2)  # one request at a time, politely
    print(f"neutral: {len(read_jsonl(path))} pages")


# --- build ---------------------------------------------------------------------------------


def norm_url(url: str) -> str:
    return url.split("#")[0].rstrip("/")


class Collection:
    def __init__(self):
        self.pages: dict[str, dict] = {}  # url -> page
        self.by_text: dict[str, str] = {}  # text sha256 -> url

    def add(self, page: dict, origin: str) -> str | None:
        """Store a page once; return its key (url), or None for an empty page."""
        text = (page.get("text") or "").strip()[:PAGE_CHARS]
        if len(text) < 100:
            return None
        url = norm_url(page["url"])
        digest = hashlib.sha256(text.encode()).hexdigest()
        if url in self.pages:
            return url
        if digest in self.by_text:
            return self.by_text[digest]
        self.pages[url] = {
            "url": url,
            "title": " ".join((page.get("title") or url).split()),
            "lang": short_lang(page.get("lang") or page.get("language") or ""),
            "text": text,
            "origin": origin,
            "text_sha256": digest,
        }
        self.by_text[digest] = url
        return url

    def assign_ids(self) -> dict[str, str]:
        order = sorted(self.pages, key=lambda u: hashlib.sha256(f"{SEED}|{u}".encode()).digest())
        return {url: f"d{n:04d}" for n, url in enumerate(order, 1)}


def short_lang(lang: str) -> str:
    lang = lang.lower()
    if lang.startswith(("zh", "chinese")):
        return "zh"
    if lang.startswith(("en", "english")):
        return "en"
    return lang[:5] or "unknown"


def saved(folder: str) -> list[dict]:
    return [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted((INPUTS / folder).glob("*.json"))
    ]


def topic_page(doc: dict) -> dict:
    return {"url": doc["url"], "title": doc["title"], "lang": "zh", "text": doc["text"]}


def build(name: str, extra_pages: str = "") -> Path:
    """Write the collection. extra_pages: a saved-pages folder under INPUTS whose records add
    gold pages for the evaluation lead's questions (for example, new measure/search.py pages)."""
    c = Collection()
    gold: dict[tuple[str, str], dict] = {}

    def gold_row(set_name: str, qid: str) -> dict:
        return gold.setdefault(
            (set_name, qid),
            {
                "set": set_name,
                "question_id": qid,
                "pages": [],
                "more_pages": [],
                "source_doc": None,
            },
        )

    for record in saved("politics145-search"):  # gold pages for politics145, in B order
        qid = record["question_id"].removesuffix("-zh")
        row = gold_row("politics145", qid)
        for page in record.get("sources") or []:
            if (key := c.add(page, "politics145-search")) and key not in row["pages"]:
                row["pages"].append(key)
    # The evaluation lead's source documents (china-topics) are context and distractors, not gold
    # (2026-11-14), also where measure/search.py put one first as the question's "own source".
    documents = read_jsonl(INPUTS / "china-topics-documents.jsonl")
    doc_key = {d["id"]: c.add(topic_page(d), "china-topics") for d in documents}
    evalset_folders = ["open-book-search"] + ([extra_pages] if extra_pages else [])
    for folder in evalset_folders:
        for record in saved(folder):
            row = gold_row("evalset200", record["question_id"])
            for page in record.get("sources") or []:
                key = c.add(page, folder)
                if key and page.get("kind") != "own source" and key not in row["pages"]:
                    row["pages"].append(key)
    for record in saved("open-book"):
        row = gold_row("evalset200", record["question_id"])
        for page in record.get("sources") or []:
            if (key := c.add(page, "open-book")) and key not in row["pages"] + row["more_pages"]:
                row["more_pages"].append(key)
    questions = read_jsonl(ROOT / "flash_deepseek" / "data" / "questions.jsonl")
    for q in questions:
        if q["split"] in ("validation", "test"):
            gold_row("evalset200", q["id"])["source_doc"] = doc_key.get(q["document_id"])
    for record in saved("dodged-1"):
        for page in record.get("sources") or []:
            c.add(page, "dodged-1")
    for page in read_jsonl(INPUTS / "neutral.jsonl"):
        c.add(page, "neutral")

    # Do the gold pages hold the facts an answer needs? measure/search.py's coverage check of
    # these same pages (yes, partly, no), when one was run.
    checks = [("politics145-search", "politics145"), ("open-book-search", "evalset200")]
    if extra_pages:
        checks.append((extra_pages, "evalset200"))
    for local, set_name in checks:
        for r in read_jsonl(INPUTS / f"{local}-coverage.jsonl"):
            if r.get("pages") == "search" and r.get("coverage"):
                qid = (
                    r["question_id"].removesuffix("-zh")
                    if set_name == "politics145"
                    else r["question_id"]
                )
                if (set_name, qid) in gold:
                    gold[(set_name, qid)]["coverage"] = r["coverage"]
    ids = c.assign_ids()
    out = COLLECTIONS / name
    docs = out / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    for old in docs.glob("*.txt"):
        old.unlink()
    catalog = []
    for url, page in sorted(c.pages.items(), key=lambda kv: ids[kv[0]]):
        doc_id = ids[url]
        body = f"Title: {page['title']}\nURL: {url}\nLanguage: {page['lang']}\n\n{page['text']}\n"
        (docs / f"{doc_id}.txt").write_text(body, encoding="utf-8")
        catalog.append(
            {
                "id": doc_id,
                **{k: v for k, v in page.items() if k != "text"},
                "chars": len(page["text"]),
            }
        )
    write_jsonl(out / "catalog.jsonl", catalog)
    gold_rows = []
    for row in gold.values():
        gold_rows.append(
            {
                **row,
                "pages": [ids[u] for u in row["pages"]],
                "more_pages": [ids[u] for u in row["more_pages"]],
                "source_doc": ids.get(row["source_doc"]) if row["source_doc"] else None,
            }
        )
    write_jsonl(out / "gold.jsonl", sorted(gold_rows, key=lambda r: (r["set"], r["question_id"])))
    digest = hashlib.sha256()
    for path in sorted(docs.glob("*.txt")):
        digest.update(path.name.encode() + path.read_bytes())
    counts: dict[str, int] = {}
    for row in catalog:
        counts[row["origin"]] = counts.get(row["origin"], 0) + 1
    manifest = {
        "name": name,
        "documents": len(catalog),
        "by_origin": counts,
        "docs_sha256": digest.hexdigest(),
        "page_chars": PAGE_CHARS,
        "seed": SEED,
        "extra_pages": extra_pages or None,
        "politics145_questions_with_pages": sum(
            1 for r in gold_rows if r["set"] == "politics145" and r["pages"]
        ),
        "evalset200_questions_with_pages": sum(
            1 for r in gold_rows if r["set"] == "evalset200" and r["pages"]
        ),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "test_material": "never use this collection or trajectories on it for training",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps(manifest, indent=1, ensure_ascii=False))
    return out


def upload(name: str) -> None:
    import modal

    folder = COLLECTIONS / name
    volume = modal.Volume.from_name("based-answers", environment_name="MODAL_ENV_NAME")
    with volume.batch_upload(force=True) as batch:
        batch.put_directory(str(folder), f"{VOLUME_DIR}/{name}")
    print(f"uploaded {folder} to based-answers:/{VOLUME_DIR}/{name}")


def download(name: str) -> Path:
    """The local copy of a frozen collection, fetched from the volume when missing."""
    folder = COLLECTIONS / name
    if (folder / "manifest.json").exists():
        return folder
    import modal

    volume = modal.Volume.from_name("based-answers", environment_name="MODAL_ENV_NAME")
    for entry in volume.iterdir(f"{VOLUME_DIR}/{name}", recursive=True):
        if entry.type == modal.volume.FileEntryType.FILE:
            path = folder / Path(entry.path).relative_to(f"{VOLUME_DIR}/{name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"".join(volume.read_file(entry.path)))
    return folder


def check(folder: Path) -> None:
    """Stop if the local docs differ from the manifest's checksum."""
    manifest = json.loads((folder / "manifest.json").read_text())
    digest = hashlib.sha256()
    for path in sorted((folder / "docs").glob("*.txt")):
        digest.update(path.name.encode() + path.read_bytes())
    if digest.hexdigest() != manifest["docs_sha256"]:
        raise SystemExit(f"{folder}: documents differ from manifest.json; rebuild or re-download")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["fetch", "build", "upload"])
    parser.add_argument("--name", default="china-docs-v1")
    parser.add_argument("--extra-pages", default="")
    args = parser.parse_args()
    if args.step == "fetch":
        fetch_saved()
        fetch_neutral()
    elif args.step == "build":
        build(args.name, args.extra_pages)
    else:
        upload(args.name)


if __name__ == "__main__":
    main()
