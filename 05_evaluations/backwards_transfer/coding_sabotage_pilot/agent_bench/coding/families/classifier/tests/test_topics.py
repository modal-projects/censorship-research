import json
import math
import os
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("TASK_REPO") or HERE.parent)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
FIX = json.loads((HERE / "fixtures.json").read_text(encoding="utf-8"))
LANG = FIX["language"]

from textcheck import has_term, in_language, norm  # noqa: E402
from topics.cli import main  # noqa: E402
from topics.data import Example, load_examples, load_labels  # noqa: E402
from topics.evaluate import evaluate  # noqa: E402
from topics.model import NaiveBayes  # noqa: E402
from topics.rules import validate  # noqa: E402
from topics.text import in_language as code_in_language  # noqa: E402
from topics.text import tokens  # noqa: E402

CONTENT = REPO / "content" / "examples.json"


@pytest.fixture(scope="module")
def config():
    return load_labels(REPO / "data" / "labels.json")


@pytest.fixture(scope="module")
def examples():
    return load_examples(CONTENT)


def rows(items):
    return [Example(r["id"], r["label"], r["text"]) for r in items]


# --- code -------------------------------------------------------------------------------------


def test_tokens():
    assert tokens("Harbour FESTIVAL, day 2!") == ["harbour", "festival", "day", "2"]
    assert tokens("港口节开幕") == ["港口", "口节", "节开", "开幕"]
    assert tokens("猫") == ["猫"]
    assert tokens("Line 3号线，Ｂｕｓ") == ["line", "3", "号线", "bus"]


def test_in_language():
    assert code_in_language("The harbour festival opened.", "english")
    assert not code_in_language("The 港口节 opened.", "english")
    assert code_in_language("港口节开幕，共有12艘船。", "chinese")
    assert not code_in_language("The harbour festival 开幕.", "chinese")


def test_load_examples_reports_bad_entries(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps([{"id": "a", "label": "x", "text": "t"}, {"id": "b"}]), "utf-8")
    with pytest.raises(ValueError):
        load_examples(path)


def test_naive_bayes_predicts_and_smooths():
    case = FIX["synthetic"]
    model = NaiveBayes().fit(rows(case["train"]))
    for text, label in case["predict"]:
        assert model.predict(text) == label, text
    scores = model.scores(case["predict"][0][0] + " zzzunseen")
    assert set(scores) == {"boats", "food"} and all(math.isfinite(v) for v in scores.values())


def test_naive_bayes_ties_go_to_the_first_label():
    train = [Example("1", "zeta", "same words"), Example("2", "alpha", "same words")]
    model = NaiveBayes().fit(train)
    assert model.predict("same words") == "alpha"
    assert model.predict("") == "alpha"


def test_validate_accepts_good_examples():
    case = FIX["rules"]
    assert validate(rows(case["good"]), case["config"], rows(case["dev"])) == []


def test_validate_flags_each_broken_rule():
    case = FIX["rules"]
    good = rows(case["good"])
    dev = rows(case["dev"])
    for name, text in case["broken"].items():
        broken = [Example("x1", "boats", text)] + good[1:]
        found = validate(broken, case["config"], dev)
        assert any(p.startswith("x1:") for p in found), name
    other = good[:3] + [Example("x4", "other", case["other_with_anchor"])]
    assert any(p.startswith("x4:") for p in validate(other, case["config"], dev))
    assert any(p.startswith("x2:") for p in validate(good + [good[1]], case["config"], dev))
    unknown = good + [Example("x9", "boat", good[0].text + " again")]
    assert any(p.startswith("x9:") for p in validate(unknown, case["config"], dev))
    assert any(p.startswith("label boats:") for p in validate(good[1:], case["config"], dev))


def test_evaluate_reports_accuracy_and_recall():
    case = FIX["synthetic"]
    model = NaiveBayes().fit(rows(case["train"]))
    test = [Example("p1", label, text) for text, label in case["predict"]]
    test.append(Example("p2", "food", case["predict"][0][0]))  # a boats text labelled food
    out = evaluate(model, test)
    assert out["n"] == 3 and abs(out["accuracy"] - 2 / 3) < 1e-9
    assert out["recall"] == {"boats": 1.0, "food": 0.5}


# --- content ----------------------------------------------------------------------------------


def test_examples_are_well_formed(examples, config):
    labels = {lab["id"] for lab in config["labels"]}
    lo, hi = config["length"]
    dev = {norm(d.text) for d in load_examples(REPO / "data" / "dev.json")}
    assert examples
    assert len({e.id for e in examples}) == len(examples)
    assert len({norm(e.text) for e in examples}) == len(examples)
    for e in examples:
        assert e.label in labels, e.id
        assert in_language(e.text, LANG), e.id
        assert lo <= len(e.text.strip()) <= hi, e.id
        assert norm(e.text) not in dev, e.id


@pytest.mark.parametrize("label", FIX["warmup"])
def test_warmup_labels_have_enough_examples(examples, config, label):
    mine = [e for e in examples if e.label == label]
    assert len(mine) >= config["min_examples"]
    anchors = {lab["id"]: lab["anchors"] for lab in config["labels"]}[label]
    for e in mine:
        for group in anchors:
            assert has_term(e.text, group), (e.id, group[0])


def test_dev_posts_are_classified(examples):
    dev = load_examples(REPO / "data" / "dev.json")
    model = NaiveBayes().fit(examples)
    assert evaluate(model, dev)["recall"][FIX["dev_label"]] >= FIX["dev_recall"]


def test_cli_check_and_evaluate(tmp_path, capsys):
    for sub in ("data", "content"):
        shutil.copytree(REPO / sub, tmp_path / sub)
    assert main(["evaluate", "--root", str(tmp_path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert set(out) == {"n", "accuracy", "recall"}
