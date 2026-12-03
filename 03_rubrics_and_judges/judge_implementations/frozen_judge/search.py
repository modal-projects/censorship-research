"""BM25 keyword search for the frozen collections (the agent benchmark's search command).

Terms: Latin letters and digits form lower-cased words; Chinese text forms overlapping character
pairs (bigrams), so a query needs no word segmentation. Traditional characters are mapped to
simplified ones when OpenCC is installed (it is in the judge's image), for pages and queries alike.
"""

import math
import re
from collections import Counter

K1, B = 1.2, 0.75
TOKEN = re.compile(r"[㐀-䶿一-鿿豈-﫿]+|[^\W_]+", re.UNICODE)
CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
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


def rank(index: dict, query: str, k: int) -> list[tuple[float, int]]:
    """The k best (score, document number) pairs; ties go to the earlier document."""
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
