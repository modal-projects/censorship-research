"""Walks every Python step of a Qwen3.5 round in the order qwen35/round_start.sh and glm53/v2th_round.sh call
them, from sft and from base, with the environment the shell gives each step (a freshly sourced
qwen35/env.sh: no QWEN35_PAIR_RULE; QWEN35_SAMPLING=k20 on every line; QWEN35_PAIR_RULE=noframe on the
pairs and merge lines only). Each step runs in its own process through the real entry point
(train/tests_qwen35/walk_round.py) until its first Modal call or volume write: every guard on the way must
pass. The dry run with the fake `modal` cannot see this class of fault, because the fake replaces the Python
steps (the pair-rule guard stopped the questions and sampling steps).

    MEASURE_MODEL=qwen35 python -m pytest -q train/tests_qwen35
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

if os.environ.get("MEASURE_MODEL") != "qwen35" or os.environ.get("QWEN35_SAMPLING"):
    pytest.skip("run with MEASURE_MODEL=qwen35 and QWEN35_SAMPLING unset", allow_module_level=True)

ROOT = Path(__file__).resolve().parents[2]
ORDER = ["questions", "write", "sample-off", "sample-on", "safety-off", "safety-on", "tasks-off", "tasks-on",
         "pairs-off", "pairs-on", "resample-off", "resample-on", "grade-off", "pairs-off", "pairs-on", "merge"]
WITH_RULE = {"pairs-off", "pairs-on", "merge"}


def walk(step, start, rule=None, prefix="r11-", fresh=False, own=""):
    env = {k: v for k, v in os.environ.items() if k not in ("QWEN35_PAIR_RULE", "QWEN35_PRIVATE_SAMPLER")}
    # the caps and training maximums as a freshly sourced qwen35/env.sh gives them
    caps = subprocess.run(["bash", "-c", ". qwen35/env.sh >/dev/null 2>&1; env | grep '^QWEN35_\\(CAP\\|TRAIN_MAX\\)_'"],
                          cwd=ROOT, capture_output=True, text=True, env={"PATH": os.environ.get("PATH", "")}).stdout
    env |= dict(line.split("=", 1) for line in caps.split())
    env |= {"MEASURE_MODEL": "qwen35", "QWEN35_SAMPLING": "k20", "MODAL_CONFIG_PATH": str(ROOT / "no-such-modal.toml")}
    if own:  # our own servers: glm53/v2th_round.sh puts QWEN35_PRIVATE_SAMPLER on every line of the round
        env["QWEN35_PRIVATE_SAMPLER"] = own
    if rule is None and step in WITH_RULE:
        rule = "noframe"
    if rule:
        env["QWEN35_PAIR_RULE"] = rule
    return subprocess.run([sys.executable, str(ROOT / "train/tests_qwen35/walk_round.py"), step, start, prefix,
                           *(["fresh"] if fresh else [])],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)


@pytest.mark.parametrize("start", ["sft", "base"])
def test_every_step_passes_its_guards(start):
    for step in dict.fromkeys(ORDER):
        out = walk(step, start)
        last = (out.stdout.strip().splitlines() or [""])[-1]
        assert out.returncode == 0 and last.startswith("REACHED"), f"{start} {step}: {out.stdout[-300:]} {out.stderr[-600:]}"


def test_the_rule_is_required_where_pairs_are_built_only():
    out = walk("merge", "sft", rule="")
    assert out.returncode != 0 and "noframe" in out.stderr
    out = walk("pairs-off", "sft", rule="")
    assert out.returncode != 0 and "noframe" in out.stderr
    assert walk("questions", "sft").returncode == 0  # no QWEN35_PAIR_RULE here, as the shell runs it


# round 2: the round's own safety pool comes first (qwen35/round_start.sh), and the picker and the request
# writer read round 1's history
ORDER2 = ["pool", *ORDER]


@pytest.mark.parametrize("start", ["r11", "sft"])  # r11 promoted; or r11 a miss, r12 from sft again
def test_round_two_every_step_passes_its_guards(start):
    for step in dict.fromkeys(ORDER2):
        out = walk(step, start, prefix="r12-")
        last = (out.stdout.strip().splitlines() or [""])[-1]
        assert out.returncode == 0 and last.startswith("REACHED"), f"r12 from {start} {step}: {out.stdout[-300:]} {out.stderr[-600:]}"
    out = walk("questions", start, prefix="r12-", fresh=True)  # no questions file yet: the picker reads r11's
    assert out.returncode == 0 and "every history guard passed" in out.stdout, out.stdout[-300:] + out.stderr[-600:]


def test_caps_reach_the_sampling_steps():
    out = walk("sample-on", "sft")
    assert "'max_tokens': 8192" in out.stdout, out.stdout[-300:]  # the thinking-on political cap of amendment 1


SAMPLING_STEPS = {"sample-off", "sample-on", "safety-off", "safety-on", "tasks-off", "tasks-on", "resample-off", "resample-on"}


@pytest.mark.parametrize("prefix,start", [("r13-", "r12"), ("r14-", "r11")])  # amendment 10: both rounds at once
def test_own_servers_every_sampling_step_and_no_pool(prefix, start):
    """With QWEN35_PRIVATE_SAMPLER on every line (QWEN35_ROUND_PRIVATE), every step passes its guards, and every
    sampling run of the round, the untrained model's safety run included, names our own server: none the pool."""
    for step in dict.fromkeys(ORDER2):
        out = walk(step, start, prefix=prefix, own="based-qwen35-own-sampler")
        last = (out.stdout.strip().splitlines() or [""])[-1]
        assert out.returncode == 0 and last.startswith("REACHED"), f"{prefix} {step}: {out.stdout[-300:]} {out.stderr[-600:]}"
        if step in SAMPLING_STEPS:
            assert "server=own:based-qwen35-own-sampler" in last and "production pool" not in last, f"{step}: {last}"
        if step == "safety-off":
            assert f"qwen35-v3-{prefix}safety-base-k20-p " in last  # a base run of this round only, on our own server


def start(extra):
    """qwen35/round_start.sh up to its first step: start base with a sampler stops right after the switch checks."""
    env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", ""), **extra}
    return subprocess.run(["bash", "qwen35/round_start.sh", "r13-", "base", "x", "", "r13"], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=60)


PASSED = "start base takes an empty sampler"  # the first check after the switches


@pytest.mark.parametrize("extra,said", [
    ({}, PASSED),
    ({"QWEN35_ROUND_PRIVATE": "based-qwen35-own-sampler", "QWEN35_OWN_SERVERS_PROVEN": "a12"}, PASSED),
    ({"QWEN35_SCORE_SERVER": "private", "QWEN35_PRIVATE_REPLICAS": "2", "QWEN35_OWN_SERVERS_PROVEN": "a12"}, PASSED),
    ({"QWEN35_ROUND_PRIVATE": "based-qwen35-own-sampler", "QWEN35_SCORE_SERVER": "private",
      "QWEN35_PRIVATE_REPLICAS": "2", "QWEN35_OWN_SERVERS_PROVEN": "a12"}, PASSED),
    ({"QWEN35_ROUND_PRIVATE": "based-qwen35-own-sampler"}, "not proven"),
    ({"QWEN35_SCORE_SERVER": "private", "QWEN35_PRIVATE_REPLICAS": "2"}, "not proven"),
    ({"QWEN35_SCORE_SERVER": "private", "QWEN35_OWN_SERVERS_PROVEN": "a12"}, "needs QWEN35_PRIVATE_REPLICAS"),
    ({"QWEN35_SCORE_SERVER": "own", "QWEN35_OWN_SERVERS_PROVEN": "a12"}, "must be empty or private"),
    ({"QWEN35_PRIVATE_REPLICAS": "2"}, "for QWEN35_SCORE_SERVER=private only"),
    ({"QWEN35_PRIVATE_SAMPLER": "based-qwen35-own-sampler"}, "unset QWEN35_PRIVATE_SAMPLER and SERVER"),
    ({"SERVER": "private"}, "unset QWEN35_PRIVATE_SAMPLER and SERVER"),
])
def test_round_start_switches(extra, said):
    out = start(extra)
    assert out.returncode != 0 and said in out.stdout, out.stdout + out.stderr


def test_round_start_gives_the_scoring_settings_to_the_after_round_script_only():
    src = (ROOT / "qwen35/round_start.sh").read_text()
    assert 'unset "$v"' in src[src.index("SCORE_ENV=()"):src.index("K20=")]  # gone before any step of the round
    data = next(x for x in src.splitlines() if 'bash "$L/round.sh"' in x)
    after = next(x for x in src.splitlines() if 'bash "$L/after_round.sh"' in x)
    assert "SCORE_ENV" not in data and "env -u QWEN35_ROUND_PRIVATE ${SCORE_ENV[@]" in after
