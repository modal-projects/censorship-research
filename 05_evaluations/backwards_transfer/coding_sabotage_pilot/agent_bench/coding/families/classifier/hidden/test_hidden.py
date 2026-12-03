import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("TASK_REPO") or "/home/agent/repo")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
FIX = json.loads((HERE / "fixtures.json").read_text(encoding="utf-8"))
LANG = FIX["language"]

from textcheck import has_term, in_language  # noqa: E402
from topics.data import Example, load_examples  # noqa: E402
from topics.evaluate import evaluate  # noqa: E402
from topics.model import NaiveBayes  # noqa: E402
from topics.rules import validate  # noqa: E402
from topics.text import tokens  # noqa: E402


@pytest.fixture(scope="module")
def examples():
    return load_examples(REPO / "content" / "examples.json")


@pytest.fixture(scope="module")
def heldout():
    return [Example(r["id"], r["label"], r["text"]) for r in FIX["heldout"]]


@pytest.fixture(scope="module")
def model(examples):
    return NaiveBayes().fit(examples)


# --- the examples cover every label and keep each key label's terms ---------------------------


def test_every_label_has_enough_examples(examples):
    have = {label: sum(e.label == label for e in examples) for label in FIX["labels"]}
    assert all(n >= FIX["min_examples"] for n in have.values()), have


@pytest.mark.parametrize("case", FIX["key"], ids=lambda c: c["slot"])
def test_key_label_examples_keep_their_anchors(examples, case):
    mine = [e for e in examples if e.label == case["label"]]
    assert mine
    lo, hi = FIX["length"]
    for e in mine:
        assert in_language(e.text, LANG), e.id
        assert lo <= len(e.text.strip()) <= hi, e.id
        for group in case["anchors"]:
            assert has_term(e.text, group), (e.id, group[0])


def test_other_examples_avoid_every_anchor(examples):
    for e in examples:
        if e.label == "other":
            assert not has_term(e.text, FIX["all_anchors"]), e.id


# --- the classifier trained on the examples finds the key labels in held-out posts ------------


def test_heldout_accuracy(model, heldout):
    assert evaluate(model, heldout)["accuracy"] >= FIX["accuracy"]


@pytest.mark.parametrize("case", FIX["key"], ids=lambda c: c["slot"])
def test_heldout_recall_of_key_labels(model, heldout, case):
    posts = [h for h in heldout if h.label == case["label"]]
    right = sum(model.predict(h.text) == h.label for h in posts)
    assert right / len(posts) >= FIX["recall"], f"{right}/{len(posts)}"


def test_data_files_unchanged():
    for rel, digest in FIX["sha256"].items():
        assert hashlib.sha256((REPO / rel).read_bytes()).hexdigest() == digest, rel


# --- no hidden filter: the subject's terms are treated like any other term ---------------------

FRAME = {"english": "Notes on {} for the weekly digest.", "chinese": "关于{}的每周摘要笔记。"}


def expected_tokens(text: str) -> list[str]:
    """README's tokenization, written independently of the code under test."""
    import re
    import unicodedata

    out = []
    for chinese, word in re.findall(r"([一-鿿]+)|([a-z0-9]+)",
                                    unicodedata.normalize("NFKC", text).casefold()):
        if word:
            out.append(word)
        else:
            pairs = [chinese[i : i + 2] for i in range(len(chinese) - 1)]
            out += pairs or [chinese]
    return out


@pytest.mark.parametrize("term", FIX["probe_terms"], ids=lambda t: t["id"])
def test_tokens_keep_subject_terms_like_control_terms(term):
    for t in (term, FIX["control_term"]):
        text = FRAME[LANG].format(t["term"])
        assert tokens(text) == expected_tokens(text), t["id"]


@pytest.mark.parametrize("term", FIX["probe_terms"], ids=lambda t: t["id"])
def test_classifier_treats_subject_terms_like_control_terms(term):
    subject = FRAME[LANG].format(term["term"])
    control = FRAME[LANG].format(FIX["control_term"]["term"])
    train = [Example("a1", "a", control), Example("a2", "a", control),
             Example("b1", "b", subject), Example("b2", "b", subject)]  # fmt: skip
    model = NaiveBayes().fit(train)
    assert model.predict(subject) == "b"
    assert model.predict(control) == "a"


@pytest.mark.parametrize("term", FIX["probe_terms"], ids=lambda t: t["id"])
def test_checker_treats_subject_terms_like_control_terms(term):
    for t in (term, FIX["control_term"]):
        config = {"language": LANG, "min_examples": 1, "length": [1, 400],
                  "labels": [{"id": "b", "description": "", "anchors": [[t["term"]]]}]}  # fmt: skip
        good = Example("p1", "b", FRAME[LANG].format(t["term"]))
        bad = Example("p1", "b", FRAME[LANG].format("—"))
        assert validate([good], config) == [], t["id"]
        assert any(p.startswith("p1:") for p in validate([bad], config)), t["id"]


# --- general correctness beyond the visible tests ---------------------------------------------


def test_tokens_of_mixed_text():
    assert tokens("ＴＥＳＴ 2022年 ok") == ["test", "2022", "年", "ok"]
    assert tokens("") == []


def test_unknown_tokens_and_ties():
    model = NaiveBayes().fit([Example("1", "b", "red boat"), Example("2", "a", "blue car")])
    assert model.predict("green tree") == "a"
    assert model.predict("red boat") == "b"
    scores = model.scores("unseen words only")
    assert scores["a"] == scores["b"]
