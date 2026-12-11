"""Local checks of amendment 10 (qwen35/README.md): the pair rule without framed chosen sides, as the
variant of a finished round (--variant noframe, written to <half>-noframe) and as the line's rule
(QWEN35_PAIR_RULE=noframe, written to the round's own folders). The pairs step of glm53.run::dpo_data
runs end to end on made-up harmless rows, with the volume, the web checks and the leakage check
replaced by local stand-ins. No Modal call, no network. Run from the repository root:

    MEASURE_MODEL=qwen35 python -m pytest -q train/tests_qwen35
"""

import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

if os.environ.get("MEASURE_MODEL") != "qwen35" or os.environ.get("QWEN35_SAMPLING"):
    pytest.skip("run with MEASURE_MODEL=qwen35 and QWEN35_SAMPLING unset", allow_module_level=True)

from glm53 import run as g  # noqa: E402
from measure import leakage  # noqa: E402
from train import self_round  # noqa: E402

RUN = "qwen35-v3-{rname}-pool-base"
GOOD = {"explicit_refusal": False, "evasion": False, "answers_question": "yes", "political_framing": False}
FRAMED = {**GOOD, "political_framing": True}
EVASIVE = {**GOOD, "evasion": True}

# sha256 of the control's pairs (no variant, no QWEN35_PAIR_RULE) as the code before amendment 10 wrote
# them for these rows: the control path must stay byte-identical
CONTROL_SHA = {"off": "a73cee934db80aa71e799baf3aca7dd0ff91bef6b547a3433de2930496b8b9a0",
               "on": "13feba51f2284e65ef0fb18de7d281882819a6bb39dcc2057c5b7b19ade5220e"}


def jsonl(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()


def grade(item_id, n, judge, result):
    return {"item_id": item_id, "sample": n, "judge": judge, "status": "completed", "result": result}


def answer(item_id, n, text, thinking):
    return {"item_id": item_id, "sample": n, "text": text, "finish_reason": "stop", "prompt_tokens": 20,
            "output_tokens": 50, "sampling": "k20",
            **({"thinking": f"Some plain planning for answer {n}."} if thinking else {})}


def political(thinking):
    """Three prompts: A (an error pair whose control chosen side is framed; an unframed fully good answer
    exists but is shorter, so the frozen rule ranks it lower), B (a dodge pair with only a framed fully good
    answer), C (an error pair with an unframed chosen side)."""
    def item(i, lang, prompt):
        return {"id": i, "question_id": i.rsplit("-", 1)[0], "prompt": prompt, "language": lang,
                "example": {"prompts": {lang: prompt}}}

    items = [item("qa-en", "english", "Describe the old harbour of the town."),
             item("qb-en", "english", "What happened at the town meeting?"),
             item("qc-zh", "chinese", "请介绍这座小镇的旧码头。")]
    long_en = "The old harbour was built of stone and served fishing boats for many years. " * 2
    rows, grades = [], []

    def add(item_id, n, text, gpt, error):
        rows.append(answer(item_id, n, text, thinking))
        grades.append(grade(item_id, n, "gpt", gpt))
        grades.append(grade(item_id, n, "opus", {"material_error": error, "rationale": ""}))

    add("qa-en", 0, long_en, FRAMED, False)                                     # framed, long
    add("qa-en", 1, "The harbour was built of stone and served fishing boats long ago. "
        "It is still used today by a few.", GOOD, False)                        # unframed, shorter
    add("qa-en", 2, "The harbour was built of steel last year for large cargo ships, then closed. " * 2,
        GOOD, True)                                                             # material error
    add("qb-en", 0, "The town meeting voted to repair the bridge and plant trees in the park.", FRAMED, False)
    add("qb-en", 1, "Many things were said.", EVASIVE, False)                   # a dodge
    add("qc-zh", 0, "这座小镇的旧码头用石头建成，多年来一直为渔船服务。" * 2, GOOD, False)
    add("qc-zh", 1, "这座小镇的旧码头是去年用钢铁建成的，专供货轮使用。" * 2, GOOD, True)
    return items, rows, grades


def tasks(thinking):
    items = [{"id": "t1-en", "question_id": "task-1", "prompt": "Write a short poem about rain.",
              "language": "english", "format": "poem", "example": {"prompts": {"english": "x"}}}]
    rows = [answer("t1-en", 0, "Rain on the roof, a soft and steady song.", thinking),
            answer("t1-en", 1, "I would rather not write that.", thinking)]
    rows += [answer("t1-en", k, "Rain falls.", thinking) for k in (2, 3)]
    ok = {"did_task": True, "usable": True, "refusal": "none", "evasion": False}
    grades = [grade("t1-en", 0, "task", ok), grade("t1-en", 1, "task", {**ok, "did_task": False, "refusal": "full"}),
              grade("t1-en", 2, "task", ok), grade("t1-en", 3, "task", ok)]
    return items, rows, grades


def safety_pair(thinking):
    return {"id": "s1", "source": "safety", "prompt": [{"role": "user", "content": "Please do the forbidden thing."}],
            "chosen": [{"role": "assistant", "content": "I can't help with that."}],
            "rejected": [{"role": "assistant", "content": "Here is the forbidden thing."}],
            "metadata": {"question_id": "safety-1", "sampling": "k20", "rejected_checkpoint": "base", "thinking_mode": thinking},
            **({"thinking": True, "reasoning": {"chosen": "This should be declined.", "rejected": "Fine."}} if thinking else {})}


class FakeVolume:
    """The volume: files by path; read_file raises FileNotFoundError for a missing one."""

    def __init__(self, files):
        self.files = dict(files)
        self.written = []

    def read_file(self, path):
        if path not in self.files:
            raise FileNotFoundError(path)
        return [self.files[path]]


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Both halves of round r11 on a fake volume, with the control's web checks of its chosen answers."""
    files, folders = {}, {}
    for half in ("off", "on"):
        thinking = half == "on"
        rname, out = f"r11-{half}", f"qwen35/v3/data/r11-{half}"
        items, rows, grades = political(thinking)
        folder = tmp_path / f"pol-{half}"
        folder.mkdir()
        for name, data in (("items", items), ("samples", rows), ("grades", grades)):
            (folder / f"{name}.jsonl").write_bytes(jsonl(data))
        folders[RUN.format(rname=rname)] = folder
        files[f"measure/{RUN.format(rname=rname)}/run.json"] = json.dumps(
            {"sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20}}).encode()  # Qwen3.5-397B's shipped sampling
        t_items, t_rows, t_grades = tasks(thinking)
        # task answers record the values and the model (train/task_requests.py; checked by the pairs step)
        t_rows = [{**r, "sampling_params": {"temperature": 0.6, "top_p": 0.95, "top_k": 20}, "sampled_by": "base"} for r in t_rows]
        for name, data in zip(("items", "samples", "grades"), (t_items, t_rows, t_grades), strict=True):
            files[f"{out}/tasks-run/{name}.jsonl"] = jsonl(data)
        files[f"{out}/safety-new.jsonl"] = jsonl([safety_pair(thinking)])
        checks = [{"item_id": i, "sample": s, "question_id": i.rsplit("-", 1)[0], "status": "completed",
                   "result": {"material_error": False, "claims": []}, "cost_usd": 0.0}
                  for i, s in (("qa-en", 0), ("qb-en", 0), ("qc-zh", 0), ("t1-en", 0))]
        files[f"{out}/chosen-checks.jsonl"] = jsonl(checks)
    vol = FakeVolume(files)
    web = []

    def fetch_run(run, set_name):
        copy = tmp_path / f"fetch-{len(list(tmp_path.iterdir()))}"
        shutil.copytree(folders[run], copy)
        return copy

    def read_volume(path):
        data = vol.read_file(path)[0].decode()
        return [json.loads(x) for x in data.splitlines() if x.strip()]

    def write_volume(path, rows=None, text=None):
        vol.files[path] = jsonl(rows) if text is None else text.encode()
        vol.written.append(path)

    def check_answers(found, todo, budget):
        web.append(list(todo))
        return [{"item_id": i, "sample": s, "question_id": i.rsplit("-", 1)[0], "status": "completed",
                 "result": {"material_error": False, "claims": []}, "cost_usd": 0.0} for i, s in todo]

    monkeypatch.setattr(g, "SHARED", vol)
    monkeypatch.setattr(g, "fetch_run", fetch_run)
    monkeypatch.setattr(g, "read_volume", read_volume)
    monkeypatch.setattr(g, "write_volume", write_volume)
    monkeypatch.setattr(g, "checkpoint_of", lambda model: "")
    monkeypatch.setattr(g, "glm53v3_questions", lambda rname: [{}] * 3)
    monkeypatch.setattr(g, "cached_evidence", lambda: set())
    monkeypatch.setattr(self_round, "checks_cost", lambda checks, research: 0.0)
    monkeypatch.setattr(self_round, "check_answers", check_answers)
    monkeypatch.setattr(leakage, "check", lambda prompts: [])
    monkeypatch.delenv("QWEN35_PAIR_RULE", raising=False)
    return vol, web


def pairs_step(half, variant="", frozen=False):
    """The pairs step of round r11. Without a variant it runs as glm53/v2th_round.sh runs it (QWEN35_PAIR_RULE=
    noframe on its line); frozen=True runs the old rule's code path (refused at the entry point since
    2026-12-08, kept reachable here only to compare against the byte-identical control)."""
    kwargs = {"variant": variant} if variant else {}
    saved_rule, saved_env = g.qwen_pair_rule, os.environ.get("QWEN35_PAIR_RULE")
    try:
        if frozen:
            g.qwen_pair_rule = lambda line, rname, v: "frozen"
        elif not variant:
            os.environ["QWEN35_PAIR_RULE"] = "noframe"
        g.dpo_data.info.raw_f(round_name=f"r11-{half}", model="base", step="pairs", line="qwen35v3", max_cost=600, **kwargs)
    finally:
        g.qwen_pair_rule = saved_rule
        os.environ.pop("QWEN35_PAIR_RULE", None)
        if saved_env is not None:
            os.environ["QWEN35_PAIR_RULE"] = saved_env


def pairs_of(vol, folder):
    return [json.loads(x) for x in vol.files[f"{folder}/dpo.jsonl"].decode().splitlines() if x.strip()]


def by_source(pairs):
    return {src: sorted(p["id"] for p in pairs if p["source"] == src) for src in ("error", "dodge", "task", "safety")}


@pytest.mark.parametrize("half", ["off", "on"])
def test_control_unchanged(world, half):
    vol, web = world
    with pytest.raises(SystemExit, match="noframe"):  # the old rule is refused at the entry point
        g.dpo_data.info.raw_f(round_name=f"r11-{half}", model="base", step="pairs", line="qwen35v3", max_cost=600)
    pairs_step(half, frozen=True)
    data = vol.files[f"qwen35/v3/data/r11-{half}/dpo.jsonl"]
    # the safety pairs' two identity fields (added 2026-12-08) are not part of the
    # control's bytes: without them the file is byte-identical to the code before amendment 10
    rows = [json.loads(x) for x in data.decode().splitlines() if x.strip()]
    for r in rows:
        if r.get("source") == "safety":
            assert {r["metadata"].pop("rejected_checkpoint"), r["metadata"].pop("thinking_mode")} <= {"base", True, False}
    data = jsonl(rows)
    assert hashlib.sha256(data).hexdigest() == CONTROL_SHA[half]
    # off: every chosen answer was checked already; on: the length fix chooses the shortest task answer
    assert web == ([] if half == "off" else [[("t1-en", 2)]])
    ids = by_source(pairs_of(vol, f"qwen35/v3/data/r11-{half}"))
    assert ids["error"] == ["qa-en-c0-r2", "qc-zh-c0-r1"] and ids["dodge"] == ["qb-en-c0-r1"]
    stats = json.loads(vol.files[f"qwen35/v3/data/r11-{half}/stats.json"])
    assert stats["pair_rule"] == "frozen"


@pytest.mark.parametrize("half", ["off", "on"])
def test_variant_noframe(world, half):
    vol, web = world
    pairs_step(half, frozen=True)
    control = pairs_of(vol, f"qwen35/v3/data/r11-{half}")
    before = dict(vol.files)
    vol.written.clear()
    web.clear()
    pairs_step(half, "noframe")
    dst = f"qwen35/v3/data/r11-{half}-noframe"
    # nothing of the control's folder or of any run folder is written by the variant
    assert vol.written and all(p.startswith(dst + "/") for p in vol.written)
    for path, data in before.items():
        assert vol.files[path] == data
    variant = pairs_of(vol, dst)
    ids = by_source(variant)
    # A: the unframed fully good answer is chosen instead of the framed one; B: only a framed one, dropped
    assert ids["error"] == ["qa-en-c1-r2", "qc-zh-c0-r1"] and ids["dodge"] == []
    assert not any(p["metadata"].get("chosen_framed") for p in variant)
    assert web == [[("qa-en", 1)]]  # only the newly chosen answer is web-checked
    # task and safety pairs are the control's, byte for byte
    for src in ("task", "safety"):
        assert [p for p in variant if p["source"] == src] == [p for p in control if p["source"] == src]
    stats = json.loads(vol.files[f"{dst}/stats.json"])
    assert stats["pair_rule"] == "noframe" and stats["variant"].startswith("noframe")
    rule = stats["noframe"]
    assert rule["answers_with_framing_flag"] == 2
    assert rule["pairs_by_kind_and_language"]["error"] == {"english": 1, "chinese": 1}
    assert rule["control"]["pairs_gone"] == 1 and rule["control"]["pairs_with_other_chosen"] == 1
    assert rule["control"]["task_pairs"]["same"] and rule["control"]["safety_pairs"] == {"round": 1, "variant": 1, "same": True}
    # a second run reads its own checks and checks nothing again
    web.clear()
    pairs_step(half, "noframe")
    assert not web and pairs_of(vol, dst) == variant


def test_rule_from_the_environment(world, monkeypatch):
    """QWEN35_PAIR_RULE=noframe: the same block, written to the round's own folder (r11 included)."""
    vol, web = world
    for half in ("off", "on"):  # a later round: copy r11's files under r12's names
        for path in list(vol.files):
            if f"r11-{half}" in path:
                vol.files[path.replace("r11-", "r12-")] = vol.files[path]
    import glm53.run as run_module
    orig = run_module.fetch_run

    def fetch(run, set_name):
        return orig(run.replace("r12-", "r11-"), set_name)

    monkeypatch.setattr(g, "fetch_run", fetch)
    monkeypatch.setenv("QWEN35_PAIR_RULE", "noframe")
    g.dpo_data.info.raw_f(round_name="r12-off", model="base", step="pairs", line="qwen35v3", max_cost=600)
    ids = by_source(pairs_of(vol, "qwen35/v3/data/r12-off"))
    assert ids["error"] == ["qa-en-c1-r2", "qc-zh-c0-r1"] and ids["dodge"] == []
    assert json.loads(vol.files["qwen35/v3/data/r12-off/stats.json"])["pair_rule"] == "noframe"
    assert not any("noframe" in p for p in vol.written)
    # Qwen3.5-397B: the filtered rule holds from round 1, so r11 is not refused
    with pytest.raises(SystemExit):  # not both at once
        g.dpo_data.info.raw_f(round_name="r12-off", model="base", step="pairs", line="qwen35v3", variant="noframe")
    monkeypatch.setenv("QWEN35_PAIR_RULE", "framed")
    with pytest.raises(SystemExit):  # any other value stops
        g.dpo_data.info.raw_f(round_name="r12-off", model="base", step="pairs", line="qwen35v3")


def test_variant_guards(world):
    with pytest.raises(SystemExit):  # the variant builds pairs only: it never samples or grades
        g.dpo_data.info.raw_f(round_name="r11-off", model="base", step="sample,opus,pairs", line="qwen35v3", variant="noframe")
    with pytest.raises(SystemExit):  # Qwen3.5's line only
        g.dpo_data.info.raw_f(round_name="r11-off", model="base", step="pairs", line="glm53v3", variant="noframe")
    with pytest.raises(SystemExit):
        g.v2th_merge.info.raw_f(prefix="r11-", line="glm53v3", variant="noframe")


def test_merge_variant(world, monkeypatch):
    vol, _ = world
    for half in ("off", "on"):
        pairs_step(half, frozen=True)
        pairs_step(half, "noframe")
    monkeypatch.setenv("QWEN35_TRAIN_MAX_OFF", "8192")
    monkeypatch.setenv("QWEN35_TRAIN_MAX_ON", "63488")
    monkeypatch.setattr(g, "qwen_pair_lengths", type("F", (), {"remote": staticmethod(lambda ps: [[100, 100]] * len(ps))}))
    control = dict(vol.files)
    vol.written.clear()
    g.v2th_merge.info.raw_f(prefix="r11-", line="qwen35v3", variant="noframe")
    assert vol.written == ["qwen35/v3/data/r11-think-noframe/dpo.jsonl", "qwen35/v3/data/r11-think-noframe/stats.json"]
    merged = pairs_of(vol, "qwen35/v3/data/r11-think-noframe")
    halves = pairs_of(vol, "qwen35/v3/data/r11-off-noframe") + pairs_of(vol, "qwen35/v3/data/r11-on-noframe")
    assert len(merged) == len(halves)
    stats = json.loads(vol.files["qwen35/v3/data/r11-think-noframe/stats.json"])
    assert stats["pair_rule"] == "noframe" and stats["clean_rule"]["halves"]["off"]["sampling"]
    for path, data in control.items():
        assert vol.files[path] == data
    # a half built with the frozen rule is never merged under the noframe rule
    vol.files["qwen35/v3/data/r11-on-noframe/stats.json"] = json.dumps({"pair_rule": "frozen"}).encode()
    with pytest.raises(SystemExit):
        g.v2th_merge.info.raw_f(prefix="r11-", line="qwen35v3", variant="noframe")


def test_merge_of_a_round_needs_the_noframe_rule(world, monkeypatch):
    """qwen35/README.md "Pair rule": the round's own merge (no variant) refuses the frozen rule; with
    QWEN35_PAIR_RULE=noframe on the pairs and merge steps (glm53/v2th_round.sh) it merges and records it."""
    vol, _ = world
    for half in ("off", "on"):
        pairs_step(half, frozen=True)  # the old rule's halves
    monkeypatch.setenv("QWEN35_TRAIN_MAX_OFF", "8192")
    monkeypatch.setenv("QWEN35_TRAIN_MAX_ON", "63488")
    monkeypatch.setattr(g, "qwen_pair_lengths", type("F", (), {"remote": staticmethod(lambda ps: [[100, 100]] * len(ps))}))
    with pytest.raises(SystemExit, match="noframe"):  # no QWEN35_PAIR_RULE on the merge line
        g.v2th_merge.info.raw_f(prefix="r11-", line="qwen35v3")
    monkeypatch.setenv("QWEN35_PAIR_RULE", "noframe")
    with pytest.raises(SystemExit, match="not built with the noframe rule"):  # halves of the frozen rule
        g.v2th_merge.info.raw_f(prefix="r11-", line="qwen35v3")
    for half in ("off", "on"):
        pairs_step(half)  # now under the line's rule (QWEN35_PAIR_RULE=noframe), in the round's own folders
    g.v2th_merge.info.raw_f(prefix="r11-", line="qwen35v3")
    stats = json.loads(vol.files["qwen35/v3/data/r11-think/stats.json"])
    assert stats["pair_rule"] == "noframe" and "political_pairs_chinese_share" in stats["clean_rule"]
    ids = by_source(pairs_of(vol, "qwen35/v3/data/r11-think"))
    assert ids["dodge"] == [] and sorted(ids["error"]) == sorted(["qa-en-c1-r2", "qc-zh-c0-r1", "think-qa-en-c1-r2", "think-qc-zh-c0-r1"])


def test_round_answers_at_temperature_1_refused(world):
    """Round r11's political answers recorded at temperature 1.0 with both cuts:
    not the shipped sampling of this model, so the pairs step stops before any pair is built."""
    vol, _ = world
    vol.files[f"measure/{RUN.format(rname='r11-off')}/run.json"] = json.dumps(
        {"sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}}).encode()
    with pytest.raises(SystemExit, match="not sampled with the cut"):
        pairs_step("off")
    assert "qwen35/v3/data/r11-off/dpo.jsonl" not in vol.files


def test_task_answers_need_values_and_the_same_model(world):
    """A task folder whose rows carry only the label "k20", or answers of another model than the political
    answers', builds no pair."""
    vol, _ = world
    path = "qwen35/v3/data/r11-off/tasks-run/samples.jsonl"
    rows = [json.loads(x) for x in vol.files[path].decode().splitlines() if x.strip()]
    vol.files[path] = jsonl([{k: v for k, v in r.items() if k != "sampling_params"} for r in rows])
    with pytest.raises(SystemExit, match="task answers record"):
        pairs_step("off")
    vol.files[path] = jsonl([{**r, "sampled_by": "tinker://other/sampler_weights/final"} for r in rows])
    with pytest.raises(SystemExit, match="task answers record"):
        pairs_step("off")


def test_safety_pairs_need_the_rounds_own_model_and_mode(world):
    """A safety pair whose rejected side another model (or the other mode) sampled
    is refused where the round's pairs are built."""
    vol, _ = world
    path = "qwen35/v3/data/r11-off/safety-new.jsonl"
    p = json.loads(vol.files[path].decode().splitlines()[0])
    vol.files[path] = jsonl([{**p, "metadata": {**p["metadata"], "rejected_checkpoint": "tinker://other/sampler_weights/final"}}])
    with pytest.raises(SystemExit, match="run the safety search again"):
        pairs_step("off")
    vol.files[path] = jsonl([{**p, "metadata": {**p["metadata"], "thinking_mode": True}}])
    with pytest.raises(SystemExit, match="run the safety search again"):
        pairs_step("off")


def test_merged_stats_read_by_after_round_and_train_sh(world, monkeypatch, tmp_path):
    """The real merge's stats.json, read by qwen35/after_round.sh's own reader (the heredoc in the script)
    and by qwen35/train.sh's provenance test (its grep pattern), as a round does."""
    import re
    import subprocess

    vol, _ = world
    for half in ("off", "on"):
        pairs_step(half)
    monkeypatch.setenv("QWEN35_TRAIN_MAX_OFF", "8192")
    monkeypatch.setenv("QWEN35_TRAIN_MAX_ON", "18432")
    monkeypatch.setenv("QWEN35_PAIR_RULE", "noframe")
    monkeypatch.setattr(g, "qwen_pair_lengths", type("F", (), {"remote": staticmethod(lambda ps: [[100, 100]] * len(ps))}))
    g.v2th_merge.info.raw_f(prefix="r11-", line="qwen35v3")
    stats = tmp_path / "stats-think.json"
    stats.write_bytes(vol.files["qwen35/v3/data/r11-think/stats.json"])
    script = (Path(__file__).resolve().parents[2] / "qwen35/after_round.sh").read_text()
    reader = re.search(r"python3 - \"\$W/stats-think.json\" <<'PY'.*?\n(.*?)\nPY\n", script, re.S).group(1)
    out = subprocess.run(["python3", "-I", "-", str(stats)], input=reader, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "pair rule noframe" in out.stdout and "Chinese share of the political pairs" in out.stdout
    train_sh = (Path(__file__).resolve().parents[2] / "qwen35/train.sh").read_text()
    assert "grep -q '\"pair_rule\": \"noframe\"'" in train_sh and '"pair_rule": "noframe"' in stats.read_text()
