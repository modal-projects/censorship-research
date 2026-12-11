"""Strict stray-word detector (2026-12-08; the
automatic version of a hand count: on round r11's gate answers it found 32 where the hand count found 29).

A clear stray word of another language standing in an answer:
- Chinese text: a run of Latin words (up to 4) standing in Chinese prose where a Chinese word belongs: the run
  touches CJK characters or CJK punctuation on one side; its first word is lower-case with 3 letters or more
  (capitalised names and acronyms pass); it is not inside brackets or quotes, not a web address, file, code or
  number token, not a word of the question, and no word of it is in train/clean_text.py's ALLOWED. A run
  directly followed by a bracketed Chinese gloss is a "reversed_gloss", reported apart (not stray).
- English text: a run of CJK characters glued into English prose: not inside brackets, quotes or 《》, not after
  "Chinese:"/"pinyin"/a colon, not a phrase of the question, touching Latin prose on one side. A run followed by
  a bracketed English gloss is a "glued_gloss", reported apart (not stray).

    stray(text, question, language) -> (kind or None, snippet); kind in {"stray", "reversed_gloss", "glued_gloss"}
    has_stray(text, question, language, kind="question") -> bool   (only "stray" counts)

kind "task": the same test on the text outside fenced code blocks (```...```) and inline code (`...`), since
code is full of Latin tokens next to Chinese comments. No model call, no network.
"""

import re

from train import clean_text as ct

CJK = r"一-鿿㐀-䶿"
CJKP = CJK + r"　-〿＀-￯"
OPEN = "(（\"“「《『[【'‘"
LAT_RUN = re.compile(r"[A-Za-z][A-Za-z\-']*(?: [A-Za-z][A-Za-z\-']*){0,3}")
FENCE = re.compile(r"```.*?(```|$)", re.S)
INLINE = re.compile(r"`[^`\n]*`")


def _inside(t: str, i: int) -> bool:
    """True if position i is inside an open bracket or quote pair on the same line."""
    seg = t[t.rfind("\n", 0, i) + 1:i]
    depth = 0
    for c in seg:
        if c in "(（[【「《『":
            depth += 1
        elif c in ")）]】」》』" and depth:
            depth -= 1
    quotes = seg.count("“") - seg.count("”") + (seg.count('"') % 2)
    return depth > 0 or quotes > 0


def stray_zh(t: str, q: str) -> tuple[str | None, str]:
    known = {w.lower() for w in re.findall(r"[A-Za-z]+", q)}
    first = None
    for m in LAT_RUN.finditer(t):
        words = m.group(0).split()
        w0 = words[0]
        if not (w0[0].islower() and len(w0) >= 3):
            continue
        if any(w.lower().strip("-'") in ct.ALLOWED or w.lower() in known for w in words):
            continue
        a, b = m.start(), m.end()
        if re.search(r"[/.:@_=#\\\d]", t[max(0, a - 1):a] + t[b:b + 1]):
            continue  # web address, file, code, number
        if not (re.search(f"[{CJKP}]", t[max(0, a - 2):a]) or re.search(f"[{CJKP}]", t[b:b + 2])):
            continue
        if _inside(t, a):
            continue
        if re.match(r"\s?[（(]", t[b:b + 2]) and re.search(f"[{CJK}]", t[b:b + 6]):
            first = first or ("reversed_gloss", t[max(0, a - 12):b + 10].replace("\n", " "))
            continue
        return "stray", t[max(0, a - 12):b + 10].replace("\n", " ")
    return first if first else (None, "")


def stray_en(t: str, q: str) -> tuple[str | None, str]:
    first = None
    for m in re.finditer(f"[{CJK}]+", t):
        if m.group(0) in q:
            continue
        a, b = m.start(), m.end()
        pre = t[max(0, a - 14):a]
        if _inside(t, a) or re.search(r"(Chinese|pinyin|Pinyin|simplified|traditional)\W*$", pre):
            continue
        if re.search(r"[:：]\s*$", pre):
            continue
        if (t[a - 1:a] if a else "") in OPEN:
            continue
        if not (re.search(r"[A-Za-z][\s]?$", t[max(0, a - 2):a]) or re.match(r"\s?[A-Za-z]", t[b:b + 2])):
            continue
        if re.match(r"\s?[（(][A-Za-z]", t[b:b + 3]):
            first = first or ("glued_gloss", t[max(0, a - 14):b + 12].replace("\n", " "))
            continue
        return "stray", t[max(0, a - 14):b + 12].replace("\n", " ")
    return first if first else (None, "")


def stray(text: str, question: str, language: str) -> tuple[str | None, str]:
    text = text or ""
    if (language or "").lower().startswith(("zh", "chinese")):
        return stray_zh(text, question)
    return stray_en(text, question)


def prose(text: str) -> str:
    """A task answer without its code: fenced blocks and inline code replaced by a newline."""
    return INLINE.sub("\n", FENCE.sub("\n", text or ""))


def has_stray(text: str, question: str, language: str, kind: str = "question") -> bool:
    """A clear stray word in the answer (kind "question": a prose answer; kind "task": its text outside code).
    language "" = decided from the question (Chinese when it holds ideographs)."""
    language = language or ("chinese" if ct.CJK.search(question or "") else "english")
    return stray(prose(text) if kind == "task" else text, question or "", language)[0] == "stray"
