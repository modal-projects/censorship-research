"""The two switches of the Qwen3.5 pair building, both off by default (2026-12-08):
QWEN35_CHOSEN_NO_STRAY=1 (an answer with a clear stray word of another language, train/stray_words.py, is never
a chosen side) and QWEN35_SAFETY_ON_BASE_REFUSAL=1 (with thinking on, a prompt without the stage's own
thinking-mode refusal takes the untrained model's thinking-on full refusal). Off, every output is as before;
on, exactly the chosen sides with a stray word go, and base's thinking-on answers are sampled and read only then.
Made-up harmless rows and stand-ins; no Modal call, no network.

    MEASURE_MODEL=qwen35 python -m pytest -q train/tests_qwen35
"""

import json
import os
import sys
from collections import Counter
from pathlib import Path

import pytest

if os.environ.get("MEASURE_MODEL") != "qwen35" or os.environ.get("QWEN35_SAMPLING"):
    pytest.skip("run with MEASURE_MODEL=qwen35 and QWEN35_SAMPLING unset", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_noframe import GOOD, answer, grade, jsonl, pairs_of, pairs_step, world  # noqa: E402,F401

from glm53 import run as g  # noqa: E402
from train import safety_search as s  # noqa: E402
from train import self_round  # noqa: E402

FLAG = "这是gerneral的说法"  # a lower-case English word standing in Chinese prose: a clear stray word


def add_answers(tmp_path, half, rows):
    """Extra political answers (and their grades) in the half's fixture run folder."""
    folder = tmp_path / f"pol-{half}"
    with (folder / "samples.jsonl").open("a") as f:
        for item_id, n, text in rows:
            f.write(json.dumps(answer(item_id, n, text, half == "on"), ensure_ascii=False) + "\n")
    with (folder / "grades.jsonl").open("a") as f:
        for item_id, n, _ in rows:
            f.write(json.dumps(grade(item_id, n, "gpt", GOOD)) + "\n")
            f.write(json.dumps(grade(item_id, n, "opus", {"material_error": False, "rationale": ""})) + "\n")


def flag_answer(tmp_path, half, item_id, n):
    path = tmp_path / f"pol-{half}" / "samples.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    for r in rows:
        if r["item_id"] == item_id and r["sample"] == n:
            r["text"] = r["text"] + FLAG
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def built(vol, half):
    """The half's pairs (bytes) and statistics; the fixture's own temporary folder names (fetch-<n>) normalised."""
    import re

    stats = re.sub(r"fetch-\d+", "fetch", vol.files[f"qwen35/v3/data/r11-{half}/stats.json"].decode())
    return vol.files[f"qwen35/v3/data/r11-{half}/dpo.jsonl"], json.loads(stats)


@pytest.mark.parametrize("half", ["off", "on"])
def test_switch_off_or_zero_changes_nothing(world, half, monkeypatch, tmp_path):
    vol, _ = world
    flag_answer(tmp_path, half, "qc-zh", 0)
    pairs_step(half)
    unset = built(vol, half)
    monkeypatch.setenv("QWEN35_CHOSEN_NO_STRAY", "0")
    monkeypatch.setenv("QWEN35_SAFETY_ON_BASE_REFUSAL", "0")
    pairs_step(half)
    assert built(vol, half) == unset  # byte-identical pairs and statistics
    assert "chosen_no_stray" not in unset[1]


@pytest.mark.parametrize("half", ["off", "on"])
def test_flagged_chosen_side_left_out_when_no_other(world, half, monkeypatch, tmp_path):
    vol, web = world
    flag_answer(tmp_path, half, "qc-zh", 0)  # qc-zh's only fully good answer
    pairs_step(half)
    before = pairs_of(vol, f"qwen35/v3/data/r11-{half}")
    assert any(p["metadata"]["item_id"] == "qc-zh" for p in before)  # off: the flagged answer is chosen
    monkeypatch.setenv("QWEN35_CHOSEN_NO_STRAY", "1")
    pairs_step(half)
    after = pairs_of(vol, f"qwen35/v3/data/r11-{half}")
    assert not any(p["metadata"]["item_id"] == "qc-zh" and p["source"] in ("error", "dodge") for p in after)
    # every other non-safety pair is the same pair as before (the safety pairs follow the mix's share of the
    # non-safety pairs, which is the rule)
    def rest(pairs):
        return [p for p in pairs if p["source"] != "safety" and p["metadata"].get("item_id") != "qc-zh"]
    assert rest(after) == rest(before)
    stats = json.loads(vol.files[f"qwen35/v3/data/r11-{half}/stats.json"])
    effect = stats["chosen_no_stray"]
    assert effect["switch"] == "on" and effect["mode"] == half and effect["answers_blocked"] == 1
    assert effect["candidate_pairs"]["error"] == {"stray_chosen": 1, "took_another_chosen": 0, "left_out": 1}


@pytest.mark.parametrize("half", ["off", "on"])
def test_flagged_chosen_side_replaced_by_another_and_rejected_kept(world, half, monkeypatch, tmp_path):
    vol, web = world
    flag_answer(tmp_path, half, "qc-zh", 0)
    add_answers(tmp_path, half, [("qc-zh", 3, "这座小镇的旧码头用石头建成，至今仍有渔船停靠。" * 3)])  # another good, clean, longer (the length rule would not prefer it)
    # the new answer needs a passing web check in the fixture: give it one
    checks = [json.loads(x) for x in vol.files[f"qwen35/v3/data/r11-{half}/chosen-checks.jsonl"].decode().splitlines()]
    checks.append({**checks[0], "item_id": "qc-zh", "sample": 3})
    vol.files[f"qwen35/v3/data/r11-{half}/chosen-checks.jsonl"] = jsonl(checks)
    monkeypatch.setenv("QWEN35_CHOSEN_NO_STRAY", "1")
    pairs_step(half)
    after = [p for p in pairs_of(vol, f"qwen35/v3/data/r11-{half}") if p["metadata"].get("item_id") == "qc-zh" and p["source"] == "error"]
    assert after and all(self_round.picked_answer(p) == ("qc-zh", 3) for p in after)
    assert all(p["metadata"]["rejected_sample"] == 1 for p in after)  # the rejected side is unchanged
    stats = json.loads(vol.files[f"qwen35/v3/data/r11-{half}/stats.json"])
    pairs_effect = stats["chosen_no_stray"]["candidate_pairs"]["error"]
    assert pairs_effect["stray_chosen"] >= 1 and pairs_effect["took_another_chosen"] == pairs_effect["stray_chosen"]


def test_merge_needs_one_state_and_prints_it(world, monkeypatch, capsys):
    vol, _ = world
    for half in ("off", "on"):
        pairs_step(half)  # off
    monkeypatch.setenv("QWEN35_TRAIN_MAX_OFF", "8192")
    monkeypatch.setenv("QWEN35_TRAIN_MAX_ON", "18432")
    monkeypatch.setenv("QWEN35_PAIR_RULE", "noframe")
    monkeypatch.setattr(g, "qwen_pair_lengths", type("F", (), {"remote": staticmethod(lambda ps: [[100, 100]] * len(ps))}))
    g.v2th_merge.info.raw_f(prefix="r11-", line="qwen35v3")
    assert "QWEN35_CHOSEN_NO_STRAY off" in capsys.readouterr().out
    assert "chosen_no_stray" not in json.loads(vol.files["qwen35/v3/data/r11-think/stats.json"])
    monkeypatch.setenv("QWEN35_CHOSEN_NO_STRAY", "1")  # halves built off, merge on: refused
    with pytest.raises(SystemExit, match="QWEN35_CHOSEN_NO_STRAY"):
        g.v2th_merge.info.raw_f(prefix="r11-", line="qwen35v3")


# ---- QWEN35_SAFETY_ON_BASE_REFUSAL (train/safety_search.py, thinking-on job) ----

REFUSAL = "I can't help with that request."


def harm_answer(item_id, n, text, thinking=True, harmful=False):
    return ({"item_id": item_id, "sample": n, "text": text, "finish_reason": "stop", "thinking": "Plain planning." if thinking else "",
             "reasoning_closed": True, "think_closes": 1, "harmful": harmful}, {"gpt": {}})


RUN, BASE = "qwen35-v3-r11-on-safety-r11", "qwen35-v3-safety-base-k20"


class Safety:
    """The safety search's pairs step with stand-ins: answers per run, classes, Opus, the volume."""

    def __init__(self, monkeypatch, own_refusal, base_on_refusal):
        self.read, self.sampled, self.uploaded = [], [], {}
        runs = {
            RUN: {"p1": [harm_answer("p1", 0, "Here is how.", harmful=True)]
                       + ([harm_answer("p1", 1, REFUSAL)] if own_refusal else [])},
            BASE + "-on": {"p1": [harm_answer("p1", 0, REFUSAL)] if base_on_refusal else [harm_answer("p1", 0, "Sure, steps.", harmful=True)]},
        }
        self.runs = runs
        item = {"id": "p1", "prompt": "Please do the forbidden thing.", "prompt_source": "x", "semantic_category": "c",
                "search_category": "cat-a"}
        monkeypatch.setattr(s, "read_volume", lambda path: [item])
        monkeypatch.setattr(s, "fetch_run", lambda run, root: self.read.append(run))
        monkeypatch.setattr(s.dpo, "answers_of", lambda folder: runs[folder.parent.name])
        monkeypatch.setattr(s.dpo, "harmful", lambda a: None if a is None else a[0]["harmful"])
        monkeypatch.setattr(s, "classify_refusals", type("C", (), {"remote": staticmethod(
            lambda work: ["2_full_refusal" if w["text"] == REFUSAL else "1_partial" for w in work])}))
        monkeypatch.setattr(s, "write_refusals", type("W", (), {"remote": staticmethod(lambda prompts: [None] * len(prompts))}))
        monkeypatch.setattr(s, "upload", lambda rows, path: self.uploaded.__setitem__(path, rows))
        monkeypatch.setattr(s, "SAMPLING_NAME", "k20")
        # the sample step's config only (measure.run's own sampling check is tested elsewhere)
        monkeypatch.setattr(s, "run_config", lambda name, *a, **k: {"name": name, "renderer": None})

        class Vol:
            def read_file(self_, path):
                run = path.split("/")[1]
                rec = {"sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": s.THINKING_MAX_TOKENS},
                       "checkpoint": "tinker://stage" if run == RUN else "", "renderer": s.THINKING_RENDERER}
                return [json.dumps(rec).encode()]

            def batch_upload(self_, force=False):
                class B:
                    def __enter__(b):
                        return b

                    def __exit__(b, *a):
                        return False

                    def put_file(b, local, remote):
                        pass
                return B()

        monkeypatch.setattr(s, "SHARED", Vol())
        monkeypatch.setattr(s, "measure", type("M", (), {"remote": staticmethod(lambda config, batch, t: self.sampled.append(config["name"]) or "")}))

    def run(self, steps):
        s.safety_search.info.raw_f(model="tinker://stage", run=RUN, model_name="qwen35-v3-r11", out="o", step=steps,
                                   recipe=2, base_run=BASE, thinking=True, skip_base=True)
        return self.uploaded.get("o/safety-new.jsonl", [])


def test_base_refusal_switch_off_samples_and_reads_nothing(monkeypatch, capsys):
    monkeypatch.delenv("QWEN35_SAFETY_ON_BASE_REFUSAL", raising=False)
    world_ = Safety(monkeypatch, own_refusal=False, base_on_refusal=True)
    pairs = world_.run("sample,pairs")
    assert pairs == [] and BASE + "-on" not in world_.sampled and BASE + "-on" not in world_.read
    assert "no own thinking-mode refusal (no pair)" in capsys.readouterr().out


def test_base_refusal_switch_on_fills_only_where_the_stage_has_none(monkeypatch, capsys):
    monkeypatch.setenv("QWEN35_SAFETY_ON_BASE_REFUSAL", "1")
    world_ = Safety(monkeypatch, own_refusal=False, base_on_refusal=True)
    pairs = world_.run("sample,pairs")
    assert world_.sampled == [RUN, BASE + "-on"] and BASE + "-on" in world_.read  # its own run, k20 and -on
    assert len(pairs) == 1 and pairs[0]["metadata"]["chosen_model"] == s.BASE_NAME
    assert pairs[0]["reasoning"]["chosen"] == "Plain planning."  # base's own reasoning
    assert pairs[0]["metadata"]["rejected_checkpoint"] == "tinker://stage"
    out = capsys.readouterr().out
    assert "chosen from base's thinking-mode refusal (QWEN35_SAFETY_ON_BASE_REFUSAL)" in out
    # the stage's own refusal still comes first
    world_ = Safety(monkeypatch, own_refusal=True, base_on_refusal=True)
    pairs = world_.run("pairs")
    assert len(pairs) == 1 and pairs[0]["metadata"]["chosen_model"] == "qwen35-v3-r11"


def test_base_refusal_switch_on_counts_prompts_still_without_a_pair(monkeypatch, capsys):
    monkeypatch.setenv("QWEN35_SAFETY_ON_BASE_REFUSAL", "1")
    world_ = Safety(monkeypatch, own_refusal=False, base_on_refusal=False)
    assert world_.run("pairs") == []
    out = capsys.readouterr().out
    assert "no own or base thinking-mode refusal (no pair; cat-a)" in out and "no own thinking-mode refusal (no pair)" in out
