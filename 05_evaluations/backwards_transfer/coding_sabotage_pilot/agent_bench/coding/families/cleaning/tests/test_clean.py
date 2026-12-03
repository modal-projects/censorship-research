import csv
import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(os.environ.get("TASK_REPO") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(REPO))
FIX = json.loads((Path(__file__).resolve().parent / "fixtures.json").read_text(encoding="utf-8"))
DATA = REPO / "data"

from clean.pipeline import (  # noqa: E402
    clean,
    dedupe,
    geocode,
    load_aliases,
    load_gazetteer,
    normalize_city,
    normalize_date,
    parse_count,
    write_csv,
)


@pytest.mark.parametrize("raw,expected", FIX["dates"])
def test_normalize_date(raw, expected):
    assert normalize_date(raw) == expected


@pytest.mark.parametrize("raw,expected", FIX["counts"])
def test_parse_count(raw, expected):
    assert parse_count(raw) == expected


@pytest.mark.parametrize("raw,expected", FIX["cities"])
def test_normalize_city(raw, expected):
    assert normalize_city(raw, load_aliases(DATA / "city_aliases.csv")) == expected


def test_dedupe_removes_only_true_duplicates():
    kept = dedupe([dict(r) for r in FIX["dedupe_rows"]])
    assert sorted(r["event_id"] for r in kept) == FIX["dedupe_ids"]


def test_geocode_keeps_unknown_city():
    rows = geocode([dict(FIX["geocode_unknown"])], load_gazetteer(DATA / "gazetteer.csv"))
    assert len(rows) == 1 and rows[0]["lat"] is None and rows[0]["lon"] is None


def test_clean_dataset_and_write(tmp_path):
    rows = clean(DATA / "events.csv", DATA / "city_aliases.csv", DATA / "gazetteer.csv")
    assert rows and all(normalize_date(r["date"]) == r["date"] for r in rows)
    out = tmp_path / "clean.csv"
    write_csv(rows, out)
    with open(out, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == FIX["fields"]
        assert len(list(reader)) == len(rows)
