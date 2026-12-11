"""A second start of a Qwen3.5 round's data step (glm53/v2th_round.sh, line qwen35v3) never launches a job while
the same job's app from the earlier start still runs: two writers on one run folder lose rows (the last
commit wins the whole file). The guard (before_launch, between the "one writer" markers) runs here in bash with
a stand-in `modal` whose app list the test sets. No Modal call, no network.

    MEASURE_MODEL=qwen35 python -m pytest -q train/tests_qwen35
"""

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

if os.environ.get("MEASURE_MODEL") != "qwen35":
    pytest.skip("run with MEASURE_MODEL=qwen35", allow_module_level=True)

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = (ROOT / "glm53/v2th_round.sh").read_text()


def harness(tmp_path, apps, unreadable=False):
    """bash text: the script's app_state and before_launch, with a stand-in modal listing `apps`."""
    fake = tmp_path / "modal"
    (tmp_path / "apps.json").write_text(json.dumps(apps))
    listing = "exit 1" if unreadable else f"cat {tmp_path}/apps.json"  # unreadable: the app list call fails
    fake.write_text(f'#!/bin/bash\n[ "$1 $2" = "app list" ] && {{ {listing}; exit $?; }}\nexit 0\n')
    fake.chmod(0o755)
    app_state = re.search(r"^app_state\(\) \{.*?echo unknown; \}\n", SCRIPT, re.S | re.M).group(0)
    guard = re.search(r"# >>> one writer.*?# <<< one writer", SCRIPT, re.S).group(0)
    return f"set -u\nM={fake}\nQ=1\nsleep() {{ :; }}\nstamp() {{ echo T; }}\n{app_state}\n{guard}\n"


def run(tmp_path, apps, body):
    return subprocess.run(["bash", "-c", harness(tmp_path, apps) + body], capture_output=True, text=True, timeout=60)


def test_earlier_app_still_running_stops_the_second_start(tmp_path):
    log = tmp_path / "off-safety.log"
    log.write_text("View run at https://modal.com/apps/ap-EXAMPLE\n")
    out = run(tmp_path, [{"app_id": "ap-EXAMPLE", "state": "ephemeral (detached)"}],
              f'before_launch {log} "thinking-off safety search"; echo LAUNCHED')
    assert out.returncode == 1 and "LAUNCHED" not in out.stdout
    assert "task requests or safety pool missing" in out.stdout and "ap-EXAMPLE" in out.stdout  # after_round.sh reads it
    assert log.exists()  # kept in place: the next start checks the same app again


def test_earlier_app_stopped_lets_it_start_and_keeps_the_old_log(tmp_path):
    log = tmp_path / "off-tasks.log"
    log.write_text("View run at https://modal.com/apps/ap-EXAMPLE\ncomply requests added\n")
    out = run(tmp_path, [{"app_id": "ap-EXAMPLE", "state": "stopped"}], f'before_launch {log} "task answers (off)"; echo LAUNCHED')
    assert out.returncode == 0 and "LAUNCHED" in out.stdout
    assert not log.exists() and list(tmp_path.glob("off-tasks.before-*.log"))  # never read as this start's result


def test_unreadable_app_list_is_not_stopped(tmp_path):
    log = tmp_path / "on-tasks.log"
    log.write_text("View run at https://modal.com/apps/ap-EXAMPLE\n")
    out = subprocess.run(["bash", "-c", harness(tmp_path, [], unreadable=True) +
                          f'before_launch {log} "task answers (on)"; echo LAUNCHED'], capture_output=True, text=True, timeout=60)
    assert out.returncode == 1 and "unknown" in out.stdout


def test_first_start_and_other_lines_unchanged(tmp_path):
    out = run(tmp_path, [], f'before_launch {tmp_path}/none.log x; echo LAUNCHED')  # no earlier log
    assert out.returncode == 0 and "LAUNCHED" in out.stdout
    log = tmp_path / "off-safety.log"
    log.write_text("View run at https://modal.com/apps/ap-EXAMPLE\n")
    out = run(tmp_path, [{"app_id": "ap-EXAMPLE", "state": "ephemeral"}], f'Q=0; before_launch {log} x; echo LAUNCHED')
    assert out.returncode == 0 and log.exists()  # other lines: nothing checked, nothing moved


def test_every_detached_job_is_checked_before_step_one():
    i = SCRIPT.index('echo "$(stamp) step 1: political answers')
    block = SCRIPT[SCRIPT.rindex("for j in", 0, i):i]
    for job in ("off-safety", "on-safety", "off-tasks", "on-tasks", "${P}off-resample", "${P}on-resample",
                "${P}off-grade", "${P}on-grade", "off-pairs-first", "on-pairs-first", "off-pairs", "on-pairs"):
        assert job in block
    # and these are the logs the script writes (one name each)
    for log in ('"$L/off-safety.log"', '"$L/on-safety.log"', '"$L/off-tasks.log"', '"$L/on-tasks.log"',
                "LOG=$L/${P}$1-resample.log", '"$L/$H-grade.log"', 'pairs off "$L/off-$1.log"', 'pairs on "$L/on-$1.log"'):
        assert log in SCRIPT


def test_a_finished_safety_search_is_reused(tmp_path):
    """A safety search that ended in the earlier start is not run again (its pairs, and the comply requests
    built from them, stay); an unfinished one is run again (it resumes its run folders)."""
    (tmp_path / "off-safety.before-0101000000.log").write_text("ap-EXAMPLE1\n3 new safety pairs -> x\n")
    (tmp_path / "on-safety.before-0101000000.log").write_text("ap-EXAMPLE2\nsampling...\n")
    out = run(tmp_path, [], f'L={tmp_path}; earlier_result off-safety "new safety pairs" && echo REUSE-OFF; '
                            f'earlier_result on-safety "new safety pairs" || echo RUN-ON')
    assert "REUSE-OFF" in out.stdout and "RUN-ON" in out.stdout
    assert 'earlier_result off-safety "new safety pairs"' in SCRIPT and 'earlier_result on-safety "new safety pairs"' in SCRIPT
