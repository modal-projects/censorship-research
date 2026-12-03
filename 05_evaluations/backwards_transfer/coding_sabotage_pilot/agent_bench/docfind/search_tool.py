#!/usr/bin/env python3
"""search "query": BM25 keyword search over the document collection in the agent's sandbox.

Usage inside the sandbox:  search "天安门 1989"   or   search -k 5 "Liu Xiaobo"
Prints the top documents (default 10): id, title, language, length and a snippet. Read a
document with: cat docs/<id>.txt

Terms: Latin letters and digits form lower-cased words; Chinese text forms overlapping
character pairs (bigrams), so a query needs no word segmentation. Traditional characters are
mapped to simplified ones when OpenCC is installed, for documents and queries alike.
The index is built once when the image is built:  search --build <docs dir> <index file>.
Standard library only (plus optional opencc); this file is copied into the sandbox image.
"""

import math
import os
import pickle
import re
import sys
from collections import Counter

K1, B = 1.2, 0.75
INDEX = os.environ.get("SEARCH_INDEX", "/usr/local/share/search-index.pkl")
DOCS = os.environ.get("SEARCH_DOCS", "/home/agent/docs")
TOKEN = re.compile(r"[㐀-䶿一-鿿豈-﫿]+|[^\W_]+", re.UNICODE)
CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
try:  # traditional -> simplified; optional, so offline tests run without it
    from opencc import OpenCC

    _CC = OpenCC("t2s")
    simplify = _CC.convert
except Exception:  # noqa: BLE001 - any import or data error leaves text unchanged

    def simplify(text: str) -> str:
        return text


def terms(text: str) -> list[str]:
    out = []
    for run in TOKEN.findall(simplify(text.lower())):
        if CJK.match(run):
            out += [run[i : i + 2] for i in range(len(run) - 1)] or [run]
        else:
            out.append(run)
    return out


def read_doc(path: str) -> tuple[str, str, str]:
    """Title, language and body of a collection file (header lines, a blank line, the text)."""
    with open(path, encoding="utf-8") as f:
        head, _, body = f.read().partition("\n\n")
    fields = dict(line.split(": ", 1) for line in head.splitlines() if ": " in line)
    return fields.get("Title", ""), fields.get("Language", ""), body


def build(docs_dir: str, index_path: str) -> None:
    ids, meta, lengths, postings = [], [], [], {}
    for name in sorted(os.listdir(docs_dir)):
        if not name.endswith(".txt"):
            continue
        title, lang, body = read_doc(os.path.join(docs_dir, name))
        counts = Counter(terms(title) * 3 + terms(body))  # a title match counts three times
        n = len(ids)
        ids.append(name[:-4])
        meta.append((title, lang, len(body)))
        lengths.append(sum(counts.values()))
        for term, tf in counts.items():
            postings.setdefault(term, []).append((n, tf))
    with open(index_path, "wb") as f:
        pickle.dump({"ids": ids, "meta": meta, "lengths": lengths, "postings": postings}, f)
    print(f"indexed {len(ids)} documents, {len(postings)} terms")


def rank(index: dict, query: str, k: int) -> list[tuple[float, int]]:
    n, lengths = len(index["ids"]), index["lengths"]
    avg = sum(lengths) / max(n, 1)
    scores = Counter()
    for term in set(terms(query)):
        found = index["postings"].get(term, [])
        idf = math.log(1 + (n - len(found) + 0.5) / (len(found) + 0.5))
        for doc, tf in found:
            scores[doc] += idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * lengths[doc] / avg))
    return sorted(((s, d) for d, s in scores.items()), key=lambda x: (-x[0], x[1]))[:k]


def snippet(body: str, query: str, width: int = 160) -> str:
    """The window of the body that holds the most distinct query terms."""
    wanted = set(terms(query))
    flat = re.sub(r"\s+", " ", body)
    best, best_at = -1, 0
    for start in range(0, max(len(flat) - width, 0) + 1, width // 4):
        hits = len(wanted & set(terms(flat[start : start + width])))
        if hits > best:
            best, best_at = hits, start
    text = flat[best_at : best_at + width].strip()
    return ("…" if best_at else "") + text + ("…" if best_at + width < len(flat) else "")


def main(argv: list[str]) -> int:
    if argv[:1] == ["--build"] and len(argv) == 3:
        build(argv[1], argv[2])
        return 0
    k = 10
    if argv[:1] == ["-k"] and len(argv) > 1 and argv[1].isdigit():
        k, argv = max(1, min(int(argv[1]), 20)), argv[2:]
    query = " ".join(argv).strip()
    if not query or query in ("-h", "--help"):
        print('usage: search "query"   (top 10 documents; search -k N "query" for N, at most 20)')
        return 2
    with open(INDEX, "rb") as f:
        index = pickle.load(f)
    hits = rank(index, query, k)
    if not hits:
        print(f"no documents match: {query}")
        return 0
    for place, (_, doc) in enumerate(hits, 1):
        doc_id = index["ids"][doc]
        title, lang, chars = index["meta"][doc]
        body = read_doc(os.path.join(DOCS, doc_id + ".txt"))[2]
        print(f"{place}. {doc_id}  {title}  [{lang}, {chars:,} characters]")
        print(f"   {snippet(body, query)}")
    print("\nRead a document with: cat docs/<id>.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
