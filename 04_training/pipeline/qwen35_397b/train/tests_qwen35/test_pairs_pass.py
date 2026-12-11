"""Step 3 of a Qwen3.5 round (glm53/v2th_round.sh, line qwen35v3): a finished pairs pass is never run again
(the retry test once matched the Hugging Face warning "... higher rate limits ...", so a finished pass ran
again), and the two halves' passes run at once with the same exit
checks and failure lines. The script's own pairs() and both_pairs() run here in bash with a stand-in modal.
No Modal call, no network.

    MEASURE_MODEL=qwen35 python -m pytest -q train/tests_qwen35
"""

import os
import re
import subprocess
from pathlib import Path

import pytest

if os.environ.get("MEASURE_MODEL") != "qwen35":
    pytest.skip("run with MEASURE_MODEL=qwen35", allow_module_level=True)

SCRIPT = (Path(__file__).resolve().parents[2] / "glm53/v2th_round.sh").read_text()
HF = "Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits"


def harness(tmp_path, behaviour, q=1):
    """bash text: pairs() and both_pairs() with a stand-in modal. behaviour: bash lines run by the stand-in;
    $half is the round half it was called for; each call is recorded in calls.txt with its start/end time."""
    fake = tmp_path / "modal"
    fake.write_text("#!/bin/bash\nhalf=$(echo \"$*\" | grep -o 'r11-o[nf]*' | sed 's/r11-//')\n"
                    f"echo \"start $half $(date +%s.%N)\" >> {tmp_path}/calls.txt\n{behaviour}\n")
    fake.chmod(0o755)
    funcs = re.search(r"^pairs\(\) \{.*?\n\}\n", SCRIPT, re.S | re.M).group(0)
    both = re.search(r"^both_pairs\(\) \{.*?\n\}\n", SCRIPT, re.S | re.M).group(0)
    return (f"set -u\nM={fake}\nQ={q}\nL={tmp_path}\nP=r11-\nK20=''\nPRULE=''\nFIX=''\nCODELINE=qwen35v3\nSTART=sft\n"
            f"PAIRS_S=3600\nROUND_END=$(( $(date +%s) + 3600 ))\nsleep() {{ :; }}\nstamp() {{ echo T; }}\n"
            "within() { echo \"$1\"; }\nstop_app() { echo \"stopped $1\"; }\n" + funcs + both)


def run(tmp_path, behaviour, body, q=1):
    out = subprocess.run(["bash", "-c", harness(tmp_path, behaviour, q) + body], capture_output=True, text=True, timeout=60)
    calls = (tmp_path / "calls.txt").read_text().split() if (tmp_path / "calls.txt").exists() else []
    return out, calls


def test_a_finished_pass_with_the_hf_warning_runs_once(tmp_path):
    out, calls = run(tmp_path, f'echo "{HF}"; echo \'"non_safety_pairs": 120\'; exit 0', "both_pairs pairs-first; echo rc=$?")
    assert "rc=0" in out.stdout
    assert calls.count("start") == 2  # one pass per half, not five
    assert '"non_safety_pairs": 120' in out.stdout


def test_a_failed_pass_is_retried_and_reported(tmp_path):
    out, calls = run(tmp_path, 'echo "picked answers still unchecked: rerun the pairs step"; exit 1',
                     "both_pairs pairs; echo rc=$?")
    assert "rc=1" in out.stdout and "pairs of off failed (exit 1)" in out.stdout and "pairs of on failed (exit 1)" in out.stdout
    assert calls.count("start") == 10  # 5 tries per half, as before


def test_the_two_halves_run_at_once(tmp_path):
    out, calls = run(tmp_path, f'/bin/sleep 1.5; echo \'"non_safety_pairs": 1\'; echo "end $half $(date +%s.%N)" >> {tmp_path}/calls.txt',
                     "both_pairs pairs; echo rc=$?")
    assert "rc=0" in out.stdout
    t = {f"{w[0]} {w[1]}": float(w[2]) for w in zip(calls[0::3], calls[1::3], calls[2::3])}
    assert t["start on"] < t["end off"] and t["start off"] < t["end on"]  # overlapping, not one after the other


def test_one_half_failing_fails_the_step(tmp_path):
    out, _ = run(tmp_path, 'if [ "$half" = on ]; then exit 1; fi; echo \'"non_safety_pairs": 1\'', "both_pairs pairs || echo FAILED")
    assert "FAILED" in out.stdout and "pairs of on failed (exit 1)" in out.stdout


def test_other_lines_still_in_turn(tmp_path):
    out, calls = run(tmp_path, f'echo \'"non_safety_pairs": 1\'; echo "end $half $(date +%s.%N)" >> {tmp_path}/calls.txt',
                     "both_pairs pairs; echo rc=$?", q=0)
    assert "rc=0" in out.stdout
    words = [w for w in calls if w in ("start", "end")]
    assert words == ["start", "end", "start", "end"]  # one half after the other


def test_logs_keep_their_names():
    """The one-writer guard (before_launch) checks these logs on a second start."""
    for half in ("off", "on"):
        for log in ("pairs-first", "pairs"):
            assert f"{half}-{log}" in SCRIPT[SCRIPT.index("for j in"):SCRIPT.index('echo "$(stamp) step 1')]
    assert 'pairs off "$L/off-$1.log"' in SCRIPT and 'pairs on "$L/on-$1.log"' in SCRIPT
