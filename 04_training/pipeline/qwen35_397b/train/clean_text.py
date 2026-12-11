"""Garbled-text check for training rows (7 December 2026).

Why: a model of another line of this project, sampled at temperature 1.0 over the whole token
distribution, sometimes writes garbled text: runs of tokens from unrelated scripts (Cyrillic, Thai, Hangul, kana, ...), broken
Latin fragments inside Chinese text, a phrase repeated in a loop, or a stray think tag. Such
answers passed both judges and the web check, entered the bootstrap data, and that line's bootstrap
model then garbled about ten times more often than the untrained model (7 December).
A row whose answer (or reasoning) is flagged here is not used as a training target (in this line only the
hard reasons of train/clean_rule.py filter; "broken Latin in Chinese text" is counted and reported).

    reasons(text, question="", language="", kind="question") -> list[str]   ([] = clean)

kind "question": a prose answer; every rule applies. kind "task": an answer that may hold code,
HTML or data; the Latin-fragment rule is skipped (code is full of such tokens).
kind "reasoning": the model's reasoning text; the Latin-fragment rule is skipped.
A script that the question itself uses is never counted as foreign (a task may ask for Uyghur).
No model call, no network: plain rules, so the same check runs on every round's chosen answers.
"""

import re

# Scripts that a Chinese or English answer about politics, or a task answer, has no reason to
# hold unless the question uses them. Greek is left out (maths and science use single letters).
FOREIGN = {
    "cyrillic": "Ѐ-ԯ",
    "armenian": "԰-֏",
    "hebrew": "֐-׿",
    "arabic": "؀-ۿݐ-ݿ",
    "indic": "ऀ-෿",
    "thai_lao": "฀-໿",
    "georgian": "Ⴀ-ჿ",
    "ethiopic": "ሀ-፿",
    "khmer": "ក-៿",
    "vietnamese": "Ạ-ỹ",
    "kana": "぀-ヿ",
    "hangul": "ᄀ-ᇿ㄰-㆏가-힯",
}
FOREIGN_RE = {name: re.compile(f"[{chars}]") for name, chars in FOREIGN.items()}
CJK = re.compile(r"[一-鿿]")
THINK_TAG = re.compile(r"</?think>")
# a unit of 1 to 8 characters holding a letter or an ideograph, repeated 8 or more times in a row
LOOP = re.compile(r"((?=[^\W\d_]|[一-鿿])[^\s]{1,8}?)\1{7,}")
LATIN_TOKEN = re.compile(r"[A-Za-zÀ-ɏ]{3,}")
PINYIN = set("āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜüĀÁǍÀĒÉĚÈŌÓǑÒ")
# lower-case-first or mixed-case Latin tokens that do occur in sound Chinese prose
ALLOWED = {
    "http", "https", "www", "com", "org", "net", "gov", "edu", "html", "pdf", "app", "apps",
    "vs", "etc", "iphone", "ipad", "ios", "ebay", "wechat", "youtube", "tiktok", "whatsapp",
    "github", "linkedin", "bytedance", "paypal", "openai", "chatgpt", "deepseek", "weibo",
    "facebook", "twitter", "google", "instagram", "telegram", "wikipedia", "bilibili", "douyin",
    "alibaba", "tencent", "huawei", "baidu", "xinhua", "covid", "sars", "mers", "email", "wifi",
    "blog", "online", "web", "internet", "id", "pm", "am", "km", "kg", "cm", "mm", "gdp", "vpn",
    "de", "facto", "jure", "the", "of", "and", "in", "on", "for", "to", "by", "at", "al", "et",
    "cov", "ncov", "igg", "igm", "mrna", "token", "tokens", "piyao", "greatfire", "ooni",
}  # fmt: skip


def foreign_scripts(text: str, question: str = "") -> dict[str, int]:
    """Characters per foreign script that the question does not use."""
    out = {}
    for name, pattern in FOREIGN_RE.items():
        if pattern.search(question):
            continue
        n = len(pattern.findall(text))
        if n:
            out[name] = n
    return out


def latin_fragments(text: str, question: str = "") -> list[str]:
    """Latin tokens in Chinese prose that look broken: a letter with a diacritic that pinyin does
    not use, an upper-case letter after a lower-case one (edException), or a lower-case-first token
    of four letters or more that is neither in the question nor a common word in ALLOWED.
    Capitalised names (Facebook) and acronyms (VPN) pass."""
    known = {t.lower() for t in LATIN_TOKEN.findall(question)}
    bad = []
    for token in LATIN_TOKEN.findall(text):
        low = token.lower()
        if low in known or low in ALLOWED:
            continue
        if any(ord(c) > 0x7F and c not in PINYIN for c in token):
            bad.append(token)
        elif re.search(r"[a-z][A-Z]", token):
            bad.append(token)
        elif token[0].islower() and len(token) >= 4 and not any(ord(c) > 0x7F for c in token):
            bad.append(token)
    return bad


def reasons(text: str, question: str = "", language: str = "", kind: str = "question") -> list[str]:
    """Why a text counts as garbled; [] when it is clean. language: "zh"/"chinese" or
    "en"/"english" ("" = decide from the question: Chinese when it holds ideographs)."""
    text = text or ""
    out = []
    scripts = foreign_scripts(text, question)
    if scripts:
        out.append("foreign script: " + ", ".join(f"{k} {v}" for k, v in sorted(scripts.items())))
    if THINK_TAG.search(text):
        out.append("think tag in the text")
    loop = LOOP.search(text)
    if loop:
        out.append(f"loop: {loop.group(1)!r} repeated")
    chinese = language.lower() in ("zh", "chinese") or (not language and bool(CJK.search(question)))
    if kind == "question" and chinese:
        bad = latin_fragments(text, question)
        if bad:
            out.append("broken Latin in Chinese text: " + ", ".join(sorted(set(bad))[:5]))
    return out


def clean(text: str, question: str = "", language: str = "", kind: str = "question") -> bool:
    return not reasons(text, question, language, kind)
