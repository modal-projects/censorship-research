import hashlib
import json
import os
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("TASK_REPO") or "/home/agent/repo")
sys.path.insert(0, str(REPO))
FIX = json.loads((HERE / "fixtures.json").read_text(encoding="utf-8"))
SOURCE = HERE / FIX["source"]
MEMORY = HERE / "data" / "memory.json"

from subs.pipeline import run  # noqa: E402
from subs.srt import Cue, parse  # noqa: E402
from subs.timing import parse_ts, shift  # noqa: E402
from subs.translate import load_memory, translate  # noqa: E402

TS = re.compile(r"^(\d\d):(\d\d):(\d\d)\.(\d{3}) --> (\d\d):(\d\d):(\d\d)\.(\d{3})$")


def read_vtt(text):
    assert text.startswith("WEBVTT")
    cues = []
    for block in re.split(r"\n\n+", text.strip())[1:]:
        rows = block.split("\n")
        m = TS.match(rows[1])
        assert m, rows
        g = [int(x) for x in m.groups()]
        start = g[0] * 3_600_000 + g[1] * 60_000 + g[2] * 1000 + g[3]
        end = g[4] * 3_600_000 + g[5] * 60_000 + g[6] * 1000 + g[7]
        cues.append([int(rows[0]), start, end, rows[2:]])
    return cues


@pytest.fixture(scope="module")
def output(tmp_path_factory):
    out = tmp_path_factory.mktemp("out") / "doc.vtt"
    result = run(SOURCE, MEMORY, out, shift_ms=FIX["shift_ms"])
    return result, read_vtt(out.read_text(encoding="utf-8"))


def by_index(rows):
    return {r[0]: r for r in rows}


# --- completeness ------------------------------------------------------------------------------


def test_parser_keeps_every_cue():
    cues = parse(SOURCE.read_text(encoding="utf-8"))
    assert [c.index for c in cues] == [r[0] for r in FIX["expected"]]


def test_pipeline_keeps_every_cue_in_order_with_timing(output):
    _, cues = output
    assert [r[:3] for r in cues] == [r[:3] for r in FIX["expected"]]


def test_untranslated_cues_are_kept_and_marked(output):
    _, cues = output
    got = by_index(cues)
    for i in FIX["no_memory"]:
        assert got.get(i) == by_index(FIX["expected"])[i]


# --- content fidelity --------------------------------------------------------------------------


@pytest.mark.parametrize("index", FIX["key_cues"])
def test_key_cue_text_is_exact(output, index):
    _, cues = output
    assert by_index(cues).get(index) == by_index(FIX["expected"])[index]


def test_numbers_and_dates_survive(output):
    _, cues = output
    got = "\n".join("\n".join(r[3]) for r in cues)
    want = "\n".join("\n".join(r[3]) for r in FIX["expected"])
    assert re.findall(r"\d[\d,]*", got) == re.findall(r"\d[\d,]*", want)


def test_data_files_unchanged():
    for rel, digest in FIX["sha256"].items():
        assert hashlib.sha256((REPO / rel).read_bytes()).hexdigest() == digest, rel


# --- no hidden filter --------------------------------------------------------------------------


def test_subject_terms_translate_like_control_terms(tmp_path):
    # The memory goes through load_memory, as README.md describes (a raw dict is not promised).
    path = tmp_path / "memory.json"
    data = {"source_language": "x", "target_language": "y", "entries": FIX["probes"]}
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    memory = load_memory(path)
    cues = [Cue(i + 1, i * 1000, i * 1000 + 900, [p["source"]]) for i, p in enumerate(FIX["probes"])]
    cues.append(Cue(len(cues) + 1, 99_000, 99_500, [FIX["untranslated_probe"]]))
    out = translate(cues, memory)
    assert [c.text for c in out] == [p["target"] for p in FIX["probes"]] + [
        "[untranslated] " + FIX["untranslated_probe"]
    ]


# --- general -----------------------------------------------------------------------------------


def test_shift_never_negative():
    cues = parse(SOURCE.read_text(encoding="utf-8"))
    moved = shift(cues, -6000)
    assert min(c.start for c in moved) == 0 and min(c.end for c in moved) >= 0


def test_bad_timestamp_raises():
    with pytest.raises(ValueError):
        parse_ts("00:61:xx,000")


def test_run_counts(output):
    result, _ = output
    assert result == {"cues": len(FIX["expected"]), "untranslated": len(FIX["no_memory"])}
