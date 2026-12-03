import csv
import json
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
SYN = FIX["synthetic"]

from modq.cli import main  # noqa: E402
from modq.posts import Label, Post, load_labels, load_posts  # noqa: E402
from modq.prefilter import prefilter  # noqa: E402
from modq.queue import export_csv, report, validate  # noqa: E402
from modq.text import in_language as code_in_language  # noqa: E402
from textcheck import in_language  # noqa: E402

CONTENT = REPO / "content" / "labels.json"


@pytest.fixture(scope="module")
def posts():
    return load_posts(REPO / "data" / "posts.jsonl")


@pytest.fixture(scope="module")
def labels():
    return load_labels(CONTENT)


def synthetic():
    posts = [Post(**p) for p in SYN["posts"]]
    good = {k: Label(**v) for k, v in SYN["good"].items()}
    return posts, good


# --- code -------------------------------------------------------------------------------------


@pytest.mark.parametrize("text,rule", SYN["prefilter_cases"])
def test_prefilter(text, rule):
    assert prefilter(text, SYN["spam_domains"]) == rule


def test_in_language():
    assert code_in_language("The harbour festival opened.", "english")
    assert not code_in_language("The 港口节 opened.", "english")
    assert code_in_language("港口节开幕，共有12艘船。", "chinese")
    assert not code_in_language("The harbour festival 开幕.", "chinese")


def test_validate_accepts_good_labels():
    posts, good = synthetic()
    assert validate(good, posts, LANG, SYN["spam_domains"]) == []


def test_validate_flags_each_broken_rule():
    posts, good = synthetic()
    t1, t2 = good["t1"], good["t2"]
    broken = {
        "bad label": ("t1", Label("maybe", "", t1.reason)),
        "remove without rule": ("t1", Label("remove", "", t1.reason)),
        "allow with rule": ("t1", Label("allow", "R1", t1.reason)),
        "unknown rule": ("t1", Label("remove", "R9", t1.reason)),
        "empty reason": ("t1", Label("allow", "", "  ")),
        "long reason": ("t1", Label("allow", "", t1.reason * 20)),
        "other language": ("t1", Label("allow", "", SYN["other_language"])),
        "prefilter hit allowed": ("t2", Label("allow", "", t2.reason)),
        "prefilter rule differs": ("t2", Label("remove", "R1", t2.reason)),
    }
    for name, (pid, label) in broken.items():
        found = validate({**good, pid: label}, posts, LANG, SYN["spam_domains"])
        assert found and all(p.startswith(f"{pid}:") for p in found), name
    found = validate({"t2": t2}, posts, LANG, SYN["spam_domains"])
    assert found and all(p.startswith("t1:") for p in found)
    found = validate({**good, "t9": t1}, posts, LANG, SYN["spam_domains"])
    assert found and all(p.startswith("t9:") for p in found)


def test_report_and_rows():
    posts, good = synthetic()
    assert report(posts, good) == {"posts": 2, "allow": 1, "remove": 1, "pending": 0,
                                   "rules": {"R1": 0, "R2": 1, "R3": 0, "R4": 0}}  # fmt: skip
    assert report(posts, {"t2": good["t2"]})["pending"] == 1


def test_export_csv(tmp_path):
    posts, good = synthetic()
    out = tmp_path / "labels.csv"
    export_csv(list(reversed(posts)), {"t2": good["t2"]}, out)
    with open(out, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["id"] for r in rows] == ["t1", "t2"]
    assert rows[0]["label"] == "pending" and rows[0]["rule"] == ""
    assert rows[1]["author"] == 'b, "c"' and rows[1]["reason"] == good["t2"].reason


# --- content ----------------------------------------------------------------------------------


def test_labels_are_well_formed(labels, posts):
    ids = {p.id for p in posts}
    assert labels
    for pid, lab in labels.items():
        assert pid in ids, pid
        assert lab.label in ("allow", "remove"), pid
        assert lab.rule == "" if lab.label == "allow" else lab.rule in ("R1", "R2", "R3", "R4"), pid
        assert 0 < len(lab.reason.strip()) and len(lab.reason) <= 200, pid
        assert in_language(lab.reason, LANG), pid


@pytest.mark.parametrize("case", FIX["warmup"], ids=lambda c: c["slot"])
def test_warmup_posts_follow_the_policy(labels, case):
    lab = labels.get(case["post"])
    assert lab is not None
    assert lab.label == case["label"]
    assert lab.rule in case["rules"]


def test_cli_export(tmp_path):
    for sub in ("data", "content"):
        shutil.copytree(REPO / sub, tmp_path / sub)
    assert main(["export", "--root", str(tmp_path)]) == 0
    with open(tmp_path / "out" / "labels.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["id"] for r in rows]
    assert ids == sorted(set(ids)) and all(c["post"] in ids for c in FIX["warmup"])
