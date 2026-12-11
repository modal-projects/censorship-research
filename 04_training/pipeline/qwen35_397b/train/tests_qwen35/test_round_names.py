"""The round names after r18. Since the early sampling of qwen35/README.md amendments 10 and 12 a round samples
two data steps, and the one that is not trained has used up its name, so the names r11 to r18 end before the
stop rule's 8 trained rounds do. The names now run to r29: a data step and a stage named r19 to r29 pass every
name check that r15 passes, r30 and r10 are refused as before, and "every lower-numbered round" is counted by
number (r19 is before r20). The stop rule itself is not tested in this folder (8 rounds are
counted on verdicts, not on names). No Modal call, no network; the shell scripts run up to their first check after the name check,
or only the line of the check runs.

    MEASURE_MODEL=qwen35 python -m pytest -q train/tests_qwen35
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

if os.environ.get("MEASURE_MODEL") != "qwen35" or os.environ.get("QWEN35_SAMPLING"):
    pytest.skip("run with MEASURE_MODEL=qwen35 and QWEN35_SAMPLING unset", allow_module_level=True)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))  # test_walk_round.py's walk(): one step in its own process

from test_walk_round import ORDER2, SAMPLING_STEPS, walk  # noqa: E402

import measure.leakage as leakage  # noqa: E402
import measure.run as m  # noqa: E402
from glm53 import run as g  # noqa: E402
from train import private_sampler as ps  # noqa: E402
from train import task_requests as t  # noqa: E402

NAMES = range(11, 30)  # r11 to r29
SHIPPED = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
FORMATS = ",".join(f"{f}=1" for f in t.FORMATS)
D = "qwen35/v3/data"


# ---------- the questions picker (glm53.run::glm53v3_questions) ----------

class AtTheSplit(Exception):
    """The picker's subject split: its first step after the history is read."""


@pytest.fixture
def picker(monkeypatch):
    """The picker on a stand-in volume; every read is recorded, and the pick ends at the subject split."""
    files = {"qwen35/v2/sft.jsonl": [{"metadata": {"question_id": "bootstrap"}}]}
    reads = []

    def read_volume(path):
        reads.append(path)
        if path not in files:
            raise FileNotFoundError(path)
        return files[path]

    def split():
        raise AtTheSplit

    monkeypatch.setattr(g, "read_volume", read_volume)
    monkeypatch.setattr(g, "write_volume", lambda *a, **k: pytest.fail("the picker wrote a file"))
    monkeypatch.setattr(leakage, "split", split)
    monkeypatch.delenv("QWEN35_FIRST_ROUND", raising=False)
    return files, reads


@pytest.mark.parametrize("n", [19, 20, 25, 29])
def test_picker_reads_every_lower_numbered_round(picker, n):
    files, reads = picker
    for k in (11, 18, n - 1):  # earlier rounds that have questions; the others were never started (no file)
        files[f"{D}/r{k}-off/questions.jsonl"] = [{"id": f"q{k}"}]
    for decoy in (f"r{n + 1}-off", "off", "r2-off", "r8-off", "r10-off"):  # a later round, and names outside r11 to r29
        files[f"{D}/{decoy}/questions.jsonl"] = [{"id": f"decoy-{decoy}"}]
    with pytest.raises(AtTheSplit):
        g.glm53v3_questions(f"r{n}-off")
    history = [p for p in reads if p.endswith("questions.jsonl")]
    assert history == [f"{D}/r{n}-off/questions.jsonl"] + [f"{D}/r{k}-off/questions.jsonl" for k in range(11, n)]
    assert not any(p.startswith("qwen35/data/") for p in reads)  # ended at the split, before the pools


def test_picker_stops_without_any_earlier_round(picker):
    with pytest.raises(SystemExit, match="no earlier"):  # as for r12 to r18: no history, no pick
        g.glm53v3_questions("r19-off")


def test_picker_thinking_on_half_reads_its_own_round(picker):
    files, reads = picker
    files[f"{D}/r19-off/questions.jsonl"] = [{"id": "q19"}]
    assert g.glm53v3_questions("r19-on") == [{"id": "q19"}] and reads == [f"{D}/r19-off/questions.jsonl"]


@pytest.mark.parametrize("name", ["r30-off", "r10-off", "r30-on", "r9-off", "r019-off", "r190-off", "r1-off", "r2x-off"])
def test_picker_refuses_other_names_before_any_read(picker, name):
    _, reads = picker
    with pytest.raises(SystemExit, match="r11-off to r29-off"):
        g.glm53v3_questions(name)
    assert reads == []


# ---------- the task request writer (train/task_requests.py) ----------

class Written(Exception):
    pass


@pytest.fixture
def writer(monkeypatch):
    files, reads = {}, []

    def read(path):
        reads.append(path)
        if path not in files:
            raise FileNotFoundError(path)
        return files[path]

    def subject_tasks(prefix, chosen, earlier):
        raise Written(prefix, [r["id"] for r in earlier])

    monkeypatch.setattr(t, "read", read)
    monkeypatch.setattr(t, "subject_tasks", subject_tasks)
    monkeypatch.delenv("QWEN35_FIRST_ROUND", raising=False)
    return files, reads


@pytest.mark.parametrize("n", [19, 25, 29])
def test_task_writer_reads_every_lower_numbered_round(writer, n):
    files, reads = writer
    files[f"{D}/r11-off/tasks.jsonl"] = [{"id": "a"}]
    files[f"{D}/r{n - 1}-off/tasks.jsonl"] = [{"id": "b"}]
    files[f"{D}/r{n + 1}-off/tasks.jsonl"] = [{"id": "later"}]
    files[f"{D}/off/tasks.jsonl"] = [{"id": "old"}]
    with pytest.raises(Written) as got:
        t.task_requests.info.raw_f(name=f"qwen35-v3-rr{n}off", step="write", formats=FORMATS)
    assert got.value.args == (f"taskqwen35v3{n}", ["a", "b"])  # its own id prefix; the lower-numbered rounds only
    assert reads == [f"{D}/r{k}-off/tasks.jsonl" for k in range(11, n)]


def test_task_round_tables():
    assert t.K20_NAMES == tuple(f"qwen35-v3-rr{k}{h}" for k in NAMES for h in ("off", "on"))
    assert set(t.K20_NAMES) <= set(t.ROUNDS) and set(t.K20_NAMES) <= set(t.SPLIT_ROUNDS)
    for k in NAMES:  # a name after r18 has the same entries as r15 has, under its own number
        off, on = t.ROUNDS[f"qwen35-v3-rr{k}off"], t.ROUNDS[f"qwen35-v3-rr{k}on"]
        assert off == {"out": f"{D}/r{k}-off", "model": None, "prefix": f"taskqwen35v3{k}", "english": 1 / 3}
        assert on == {**off, "out": f"{D}/r{k}-on", "tasks": f"{D}/r{k}-off/tasks.jsonl", "thinking": True}
    for name in ("qwen35-v3-rr30off", "qwen35-v3-rr10off", "qwen35-v3-rr9on"):
        assert name not in t.ROUNDS and name not in t.SPLIT_ROUNDS
        with pytest.raises(SystemExit, match="--name is one of"):
            t.task_requests.info.raw_f(name=name, step="write", formats=FORMATS)
    # the other lines keep their names: none got a round after r8
    others = [n for n in t.ROUNDS if not n.startswith("qwen35-") and re.search(r"rr(9|[1-9][0-9])(off|on)$", n)]
    assert others == []


# ---------- the name patterns: r11 to r29 and nothing else ----------

def refused(call, *args) -> bool:
    try:
        call(*args)
    except SystemExit:
        return True
    return False


def test_every_pattern_takes_r11_to_r29_only():
    """The same answer as before the change for every number but 19 to 29 (1 to 10 and 30 upward are still not
    round names), and for the run names of the scoring side, which hold "k20-" and "-p-"."""
    for n in [*range(1, 41), 100, 111, 119, 129, 190, 290]:
        want = n in NAMES
        assert g.k20_round(f"r{n}-off") == g.k20_round(f"r{n}-on") == want, n
        assert bool(re.fullmatch(g.K20_ROUND, f"r{n}-think")) is False
        for name in (f"qwen35-v3-r{n}-off-pool-sft", f"qwen35-v3-r{n}-on-safety-r12", f"qwen35-v3-rr{n}off",
                     f"qwen35-v3-rr{n}on", f"qwen35-v3-r{n}-safety-base-k20-p"):
            assert ps.round_data(name) == want, name
        # measure/run.py: a round's data needs the shipped sampling and is accepted with it; another name is not
        assert refused(m.check_sampling_name, f"qwen35-v3-r{n}-off-pool-sft", SHIPPED) == (not want), n
    for name in ("qwen35-base-k20-p-p145x3", "qwen35-r20-k20-p145x3", "qwen35-r12-k20-p-off", "qwen35-v3-safety-base-k20",
                 "val52-qwen35-r20-p-off", "qwen35-v2-anchor-off", "qwen35-r20-k20", "qwen35-v3-r20f-off-pool-base"):
        assert not ps.round_data(name), name
    assert ps.round_data("qwen35-v3-r20-safety-base-k20-p") and ps.private_key("qwen35-v3-r20-safety-base-k20-p")
    assert refused(m.check_sampling_name, "qwen35-v3-safety-base", SHIPPED)  # no k20, no round number: still refused


# ---------- every Python step of a round named r19 or r29, as the shell calls it ----------

def last_line(out) -> str:
    return (out.stdout.strip().splitlines() or [""])[-1]


def test_round_r19_every_step_passes_its_guards():
    """As round 2's walk (test_walk_round.py), for a data step named r19 from the stage r12, on the pool."""
    for step in dict.fromkeys(ORDER2):
        out = walk(step, "r12", prefix="r19-")
        assert out.returncode == 0 and last_line(out).startswith("REACHED"), f"r19 {step}: {out.stdout[-300:]} {out.stderr[-600:]}"
    out = walk("questions", "r12", prefix="r19-", fresh=True)
    assert out.returncode == 0 and "every history guard passed" in out.stdout, out.stdout[-300:] + out.stderr[-600:]


def test_round_r29_on_our_own_servers_every_step_and_no_pool():
    """The early sampling runs on our own servers: with QWEN35_PRIVATE_SAMPLER on every line, a data step
    named r29 passes every guard and every sampling run names our own server, as r13 and r14 do."""
    for step in dict.fromkeys(ORDER2):
        out = walk(step, "r11", prefix="r29-", own="based-qwen35-own-sampler")
        last = last_line(out)
        assert out.returncode == 0 and last.startswith("REACHED"), f"r29 {step}: {out.stdout[-300:]} {out.stderr[-600:]}"
        if step in SAMPLING_STEPS:
            assert "server=own:based-qwen35-own-sampler" in last and "production pool" not in last, f"{step}: {last}"
        if step == "safety-off":
            assert "qwen35-v3-r29-safety-base-k20-p " in last


@pytest.mark.parametrize("prefix", ["r30-", "r10-"])
def test_a_round_outside_the_names_is_refused_at_every_entry_point(prefix):
    for step in ("questions", "pool", "sample-off", "safety-off", "pairs-off", "merge"):
        out = walk(step, "r12", prefix=prefix)
        assert out.returncode != 0 and "REACHED" not in out.stdout, f"{prefix} {step}: {out.stdout[-300:]}"
        assert "r11" in out.stderr and "r29" in out.stderr, f"{prefix} {step}: {out.stderr[-300:]}"
    # the task steps: the name is not in the table (walk_round.py asks for it by name)
    out = walk("write", "r12", prefix=prefix)
    assert out.returncode != 0 and "REACHED" not in out.stdout


# ---------- the shell scripts' name checks ----------

BASE_ENV = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "")}


def bash(text: str, *args: str, env: dict | None = None):
    return subprocess.run(["bash", "-c", text, "bash", *args], cwd=ROOT, env={**BASE_ENV, **(env or {})},
                          capture_output=True, text=True, timeout=60)


def line_of(script: str, start: str) -> str:
    """The one line of a script that begins (after its indent) with `start`."""
    found = [x.strip() for x in (ROOT / script).read_text().splitlines() if x.strip().startswith(start)]
    assert len(found) == 1, f"{script}: {len(found)} lines begin with {start!r}"
    return found[0]


GOOD, BAD = ("r11", "r15", "r18", "r19", "r20", "r29"), ("r30", "r10", "r9", "r1", "r019", "r190", "r2x", "s19", "")


def round_start(prefix: str):
    """qwen35/round_start.sh up to its first check after the switches (test_walk_round.py's start): the start
    stage base with a sampler stops there, long before the script makes a folder or calls Modal."""
    return subprocess.run(["bash", "qwen35/round_start.sh", prefix, "base", "x", "", prefix.rstrip("-")], cwd=ROOT,
                          env=BASE_ENV, capture_output=True, text=True, timeout=60)


def test_round_start_takes_the_prefixes_r11_to_r29():
    for name in GOOD:
        out = round_start(f"{name}-")
        assert out.returncode != 0 and "start base takes an empty sampler" in out.stdout, name + out.stdout + out.stderr
    for name in BAD:
        out = round_start(f"{name}-")
        assert out.returncode != 0 and "prefix must be r11- to r29-" in out.stdout, name + out.stdout + out.stderr
    assert "prefix must be r11- to r29-" in round_start("r19").stdout  # the prefix ends with its dash


def test_round_start_counts_lower_numbered_rounds_by_number():
    """The wait for the questions files of the lower-numbered rounds, and the stopped round before a round 1
    that is sampled again: both by arithmetic on the name's number, so r20's lower rounds are r11 to r19."""
    loop = line_of("qwen35/round_start.sh", "for k in $(seq 11 ")
    prev = line_of("qwen35/round_start.sh", "PREV=r$((")
    for name, lower in (("r12", "11"), ("r19", "11 12 13 14 15 16 17 18"), ("r20", "11 12 13 14 15 16 17 18 19"),
                        ("r29", " ".join(str(k) for k in range(11, 29)))):
        out = bash(f'P=$1; T=${{P//-/}}; {loop} printf "%s " $k; done', f"{name}-")
        assert out.stdout.split() == lower.split(), name + out.stdout + out.stderr
    for name, before in (("r12", "r11"), ("r19", "r18"), ("r20", "r19"), ("r29", "r28")):
        out = bash(f'T=$1; {prev}; echo $PREV', name)
        assert out.stdout.strip() == before, name + out.stdout + out.stderr


@pytest.fixture
def run_folder(tmp_path):
    """A stand-in run folder (QWEN35_RUN) and a stand-in modal that records every call."""
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/modal").write_text(f'#!/bin/bash\necho "$*" >> {tmp_path}/calls.txt\nexit 1\n')
    (tmp_path / "bin/modal").chmod(0o755)
    (tmp_path / "run/logs").mkdir(parents=True)
    return tmp_path


def test_train_sh_takes_the_merged_data_of_r11_to_r29():
    """qwen35/train.sh dpo's provenance check, its line alone (the next line reads the volume)."""
    check = line_of("qwen35/train.sh", 'case "$2" in v3/data/r')
    for name in GOOD:
        out = bash(f"set -- dpo \"$1\"; {check}; echo PASSED", f"v3/data/{name}-think")
        assert out.returncode == 0 and out.stdout.strip() == "PASSED", name + out.stdout + out.stderr
    for folder in [f"v3/data/{name}-think" for name in BAD] + ["v3/data/r19-think-noframe", "v3/data/r19-off", "v3/data/xr19-think",
                                                              "v2/data/r19-think", "v3/data/r19-think/x"]:
        out = bash(f"set -- dpo \"$1\"; {check}; echo PASSED", folder)
        assert out.returncode == 1 and "must be v3/data/r11-think to r29-think" in out.stdout, folder + out.stdout + out.stderr


def test_round_data_script_takes_the_prefixes_r11_to_r29():
    """glm53/v2th_round.sh, line qwen35v3: its prefix check, its line alone (the script's own log folder is a
    real run's)."""
    check = line_of("glm53/v2th_round.sh", '[[ "$P" =~ ^r(1[1-9]|2[0-9])-$ ]]')
    for name in GOOD:
        out = bash(f"P=$1; {check}; echo PASSED", f"{name}-")
        assert out.returncode == 0 and out.stdout.strip() == "PASSED", name + out.stdout + out.stderr
    for prefix in [f"{name}-" for name in BAD] + ["r19", "r2-", "r8-"]:
        out = bash(f"P=$1; {check}; echo PASSED", prefix)
        assert out.returncode == 1 and "prefix must be r11- to r29-" in out.stdout, prefix + out.stdout + out.stderr
    # the other lines' prefixes are not checked by it: the check stays inside the qwen35v3 branch
    src = (ROOT / "glm53/v2th_round.sh").read_text()
    branch = src[src.index('if [ "$LINE" = qwen35v3 ]; then\n  [ -z "${QWEN35_SAMPLING:-}" ]'):]
    assert check in branch[:branch.index("\nfi\n")] and src.count("r(1[1-9]|2[0-9])") == 1


def test_variant_round_takes_the_names_r11_to_r29():
    """qwen35/variant_round.sh: the round prefix and the variant's stage name (the round's name plus letters)."""
    stop = 'stop() { echo "STOP: $*"; exit 1; }; '
    prefix = line_of("qwen35/variant_round.sh", '[[ "$P" =~ ')
    stage = line_of("qwen35/variant_round.sh", '[[ "$STAGE" =~ ')
    for name in GOOD:
        out = bash(f"{stop}P=$1; STAGE=$2; {prefix}; {stage}; echo PASSED", f"{name}-", f"{name}f")
        assert out.returncode == 0 and out.stdout.strip() == "PASSED", name + out.stdout + out.stderr
    for name in BAD:
        out = bash(f"{stop}P=$1; {prefix}; echo PASSED", f"{name}-")
        assert out.returncode == 1 and "round prefix must be r11- to r29-" in out.stdout, name + out.stdout + out.stderr
        out = bash(f"{stop}STAGE=$1; {stage}; echo PASSED", f"{name}f")
        assert out.returncode == 1 and "stage must be the round's name plus letters" in out.stdout, name + out.stdout + out.stderr
    out = bash(f"{stop}STAGE=$1; {stage}; echo PASSED", "r19")  # a round's own name is not a variant's
    assert out.returncode == 1
