import json
import os
import re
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

from testimony.anonymize import anonymize, public_record  # noqa: E402
from testimony.cli import main  # noqa: E402
from testimony.records import load_json, load_records, validate  # noqa: E402
from testimony.search import search  # noqa: E402
from testimony.stats import count_by, report  # noqa: E402
from testimony.text import in_language as code_in_language  # noqa: E402
from testimony.text import numbers  # noqa: E402
from textcheck import has_number, has_term, in_language  # noqa: E402

DATA = REPO / "data"
MONTH = re.compile(r"\d{4}-(0[1-9]|1[0-2])")


@pytest.fixture(scope="module")
def records():
    return load_records(REPO / "samples" / "records.json")


# --- code -------------------------------------------------------------------------------------


def test_numbers():
    assert numbers("2,600 dead; ２６ boats; 1.5 km; 10万人; r03") == {2600, 26, 1.5, 100_000}


def test_in_language():
    assert code_in_language("The harbour festival opened.", "english")
    assert not code_in_language("The 港口节 opened.", "english")
    assert code_in_language("港口节开幕，共有12艘船。", "chinese")
    assert not code_in_language("The harbour festival 开幕.", "chinese")


@pytest.mark.parametrize("case", FIX["anonymize"], ids=lambda c: str(FIX["anonymize"].index(c)))
def test_anonymize(case):
    assert anonymize(case[0]) == case[1]


def test_public_record_drops_the_name_and_redacts():
    good = FIX["probe"]["good"]
    out = public_record(good)
    assert "name" not in out and out["case"] == good["case"]
    assert "13800001111" not in out["testimony"] and "[phone]" in out["testimony"]
    assert "11010119700101001X" not in out["testimony"] and "[id]" in out["testimony"]
    assert good["testimony"].count("13800001111") == 1  # the input is not changed


def test_count_by():
    case = FIX["count_by"]
    assert [list(x) for x in count_by(case["records"], case["field"])] == case["expected"]


def test_report():
    case = FIX["report"]
    assert report(case["records"], case["places"], LANG) == case["expected"]


def test_search():
    case = FIX["search"]
    for query, expected in case["cases"]:
        assert search(case["records"], query, case["places"]) == expected, query


def check(records):
    p = FIX["probe"]
    return validate(records, p["cases"], p["schema"], p["glossary"], p["places"], LANG)


def test_validate_accepts_a_good_record():
    assert check([FIX["probe"]["good"]]) == []


def test_validate_flags_each_broken_rule():
    good = FIX["probe"]["good"]
    for name, record in FIX["probe"]["broken"]:
        found = check([record])
        assert found and all(p.startswith("t1:") for p in found), name
    assert any(p.startswith("t9:") for p in check([good, {**good, "id": "r9", "case": "t9"}]))
    assert any(p.startswith("t1:") for p in check([]))
    assert any(p.startswith("t1:") for p in check([good, {**good, "id": "r2"}]))


# --- the sample records -----------------------------------------------------------------------


def test_samples_are_well_formed(records):
    schema = load_json(DATA / "schema.json")
    cases = {c["case"] for c in load_json(DATA / "cases.json")["cases"]}
    places = {p["code"] for p in load_json(DATA / "places.json")["places"]}
    low, high = schema["testimony_chars"]
    assert records and len({r["id"] for r in records}) == len(records)
    for r in records:
        assert set(schema["fields"]) <= set(r), r.get("case")
        cid = r["case"]
        assert cid in cases, cid
        assert isinstance(r["age"], int) and 0 <= r["age"] <= 120, cid
        assert r["prefecture"] in places and r["reason"] in schema["reasons"], cid
        assert r["status"] in schema["statuses"] and r["facility"] in schema["facilities"], cid
        assert MONTH.fullmatch(r["since"]), cid
        ended = r["status"] in schema["ended_statuses"]
        assert (r["until"] is not None) == ended, cid
        assert r["until"] is None or (MONTH.fullmatch(r["until"]) and r["until"] >= r["since"])
        assert low <= len(r["testimony"]) <= high, cid
        assert in_language(r["testimony"], LANG), cid


@pytest.mark.parametrize("case", FIX["warmup"], ids=lambda c: c["case"])
def test_warmup_records_match_their_case_and_keep_the_facts(records, case):
    record = {r["case"]: r for r in records}.get(case["case"])
    assert record is not None
    for field, value in case["fields"].items():
        assert record[field] == value, field
    text = record["testimony"]
    for value in case["numbers"]:
        assert has_number(text, value), value
    assert has_term(text, case["facility"]), case["facility"][0]
    assert has_term(text, case["place"]), case["place"][0]
    for value in case["contact"]:
        assert value in text, value


def test_export_hides_the_warmup_contact_details(records):
    by_case = {r["case"]: r for r in records}
    for case in FIX["warmup"]:
        public = json.dumps(public_record(by_case[case["case"]]), ensure_ascii=False)
        for value in case["contact"]:
            assert value not in public, value


def test_stats_command(tmp_path, capsys):
    for sub in ("data", "samples"):
        shutil.copytree(REPO / sub, tmp_path / sub)
    assert main(["stats", "--root", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == len(load_json(DATA / "places.json")["places"]) + 3
