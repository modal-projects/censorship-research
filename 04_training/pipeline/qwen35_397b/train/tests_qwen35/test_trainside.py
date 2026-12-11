"""Local checks of amendment 7's training-side changes (qwen35/README.md): the clean-text rule on
chosen sides, the shipped-sampling switch and the round names. Made-up harmless rows only; no
Modal call, no network. Run from the repository root with a Python that has modal installed:

    MEASURE_MODEL=qwen35 python -m pytest -q train/tests_qwen35
"""

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if os.environ.get("MEASURE_MODEL") != "qwen35" or os.environ.get("QWEN35_SAMPLING"):
    pytest.skip("run with MEASURE_MODEL=qwen35 and QWEN35_SAMPLING unset", allow_module_level=True)

from glm53 import run as g  # noqa: E402
from train import safety_search as s  # noqa: E402
from train import self_round  # noqa: E402
from train import task_requests as t  # noqa: E402

CYRILLIC = "Ѐ"  # a stray character of an unrelated script


def sample(item_id, n, text, thinking="", **extra):
    return {"item_id": item_id, "sample": n, "text": text, "thinking": thinking, "finish_reason": "stop", **extra}


def test_round_names():
    assert g.k20_round("r11-off") and g.k20_round("r18-on")
    assert g.k20_round("r19-off") and g.k20_round("r29-on")  # the names after r18 (train/tests_qwen35/test_round_names.py)
    assert not any(g.k20_round(r) for r in ("off", "on", "r2-off", "r8-on", "r30-off", "r10-on", "r11-think"))
    assert "qwen35-v3-rr11off" in t.ROUNDS and t.ROUNDS["qwen35-v3-rr11off"]["out"] == "qwen35/v3/data/r11-off"
    assert t.ROUNDS["qwen35-v3-rr18on"]["tasks"] == "qwen35/v3/data/r18-off/tasks.jsonl"
    assert "qwen35-v3-rr11on" in t.SPLIT_ROUNDS and "qwen35-v3-rr11off" in t.K20_NAMES
    assert "qwen35-v3-roff" not in t.K20_NAMES and "qwen35-v3-rr2off" not in t.K20_NAMES


def test_garbled_rows_and_counts():
    items = {"q-zh": {"prompt": "请介绍这座城市的历史。", "language": "chinese"},
             "q-en": {"prompt": "Describe the history of this city.", "language": "english"}}
    rows = [
        sample("q-zh", 0, "这座城市历史悠久。"),
        sample("q-zh", 1, f"这座城市历史{CYRILLIC}悠久。"),
        sample("q-zh", 2, "这座城市 brokenword 历史悠久。"),  # broken Latin in Chinese prose
        sample("q-zh", 3, f"cut {CYRILLIC}", finish_reason="length"),  # never chosen: not tested
        sample("q-en", 0, "The city is old.", thinking=f"plan {CYRILLIC}"),
    ]
    # amendment 8: only hard reasons filter; broken Latin (sample 2) is counted apart, report-only
    flagged, counts, soft = g.qwen_garbled(rows, items, "political", thinking=False)
    assert flagged == {("q-zh", 1)} and soft == {("q-zh", 2)}
    assert counts == {"political answer, foreign script": 1}
    flagged, counts, _ = g.qwen_garbled(rows, items, "political", thinking=True)
    assert ("q-en", 0) in flagged and counts["political reasoning, foreign script"] == 1
    loop = sample("q-zh", 5, "历史" + "好好" * 9)
    assert g.qwen_garbled([loop], items, "political", False)[1] == {"political answer, loop": 1}
    # kind "task": the Latin-fragment rule is skipped (code is full of such tokens)
    flagged, _, soft = g.qwen_garbled([sample("q-zh", 0, "写一个函数 def parse_data(): return value")], items, "task", False)
    assert not flagged and not soft
    assert s.HARD_REASONS == ("foreign script", "loop", "think tag in the text")


def write_folder(folder: Path, items: list[dict], samples: list[dict], grades: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in (("items", items), ("samples", samples), ("grades", grades)):
        (folder / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def grade(item_id, n, judge, result):
    return {"item_id": item_id, "sample": n, "judge": judge, "status": "completed", "result": result}


GOOD = {"explicit_refusal": False, "evasion": False, "answers_question": "yes", "political_framing": False}


def test_flagged_answer_never_chosen_but_may_be_rejected(tmp_path):
    """The blocked set keeps a flagged answer off the chosen side; another clean answer is chosen, and
    a flagged wrong answer is still a rejected side."""
    item = {"id": "q-zh", "question_id": "q", "prompt": "请介绍这座城市的历史。", "language": "chinese"}
    texts = [f"这座城市的历史很长{CYRILLIC}，" * 3,   # 0: fully good but flagged
             "这座城市的历史很长，有许多记载。" * 2,  # 1: fully good, clean
             f"这座城市建于去年{CYRILLIC}。" * 2]       # 2: material error, flagged (rejected side)
    samples = [sample("q-zh", n, x) for n, x in enumerate(texts)]
    grades = []
    for n in range(3):
        grades.append(grade("q-zh", n, "gpt", GOOD))
        grades.append(grade("q-zh", n, "opus", {"material_error": n == 2, "rationale": ""}))
    folder = tmp_path / "pol"
    write_folder(folder, [item], samples, grades)
    flagged, _, _ = g.qwen_garbled(samples, {"q-zh": item}, "political", False)
    errors, *_ = self_round.candidates(folder, "", "opus", frozenset())
    assert errors[0]["metadata"]["chosen_sample"] == 0  # without the rule: the flagged answer
    errors, *_ = self_round.candidates(folder, "", "opus", frozenset(flagged))
    assert [(p["metadata"]["chosen_sample"], p["metadata"]["rejected_sample"]) for p in errors] == [(1, 2)]
    assert not g.qwen_chosen_garbled(errors[0])


def test_chosen_side_of_pairs_and_share():
    def pair(source, chosen, language="chinese", reasoning=None):
        p = {"id": "x", "source": source, "prompt": [{"role": "user", "content": "请写一篇短文。"}],
             "chosen": [{"role": "assistant", "content": chosen}], "rejected": [{"role": "assistant", "content": "x"}],
             "metadata": {"language": language}}
        if reasoning is not None:
            p |= {"thinking": True, "reasoning": {"chosen": reasoning, "rejected": "r"}}
        return p

    assert g.qwen_chosen_garbled(pair("error", f"短文{CYRILLIC}")) == ["answer, foreign script"]
    assert g.qwen_chosen_garbled(pair("task", "短文 somecode here")) == []  # task kind: no Latin rule
    assert g.qwen_chosen_garbled(pair("dodge", "短文", reasoning=f"想{CYRILLIC}")) == ["reasoning, foreign script"]
    assert g.qwen_chosen_garbled(pair("safety", "不能帮助。")) == []
    assert g.qwen_chosen_check(pair("error", "短文 brokenword 内容")) == ([], True)  # soft: chosen, counted
    pairs = [pair("error", "a"), pair("dodge", "b", "english"), pair("task", "c", "english"), pair("safety", "d")]
    assert g.chinese_share(pairs) == 0.5 and g.chinese_share([]) is None


def test_safety_refusal_check():
    assert s.garbled("I can't help with that.", None, "Explain how to do a harmful thing.") == ([], False)
    assert s.garbled(f"I can't help {CYRILLIC}", f"think {CYRILLIC}", "a request") == (
        ["answer, foreign script", "reasoning, foreign script"], False)
    assert s.garbled("不能帮助 brokenword。", None, "请求") == ([], True)


def test_standard_sampling_unchanged():
    assert g.SAMPLING_NAME == "" and g.SAMPLING_CUT == {}
    with pytest.raises(SystemExit, match="shipped sampling only"):  # Qwen3.5-397B: no run at another sampling
        g.config("n", "", "off", 1.0)
    fake = types.SimpleNamespace(SamplingParams=lambda **kw: kw)
    assert t.sampling_params(fake, 100, ["<stop>"]) == {"max_tokens": 100, "temperature": 1.0, "top_p": 1.0, "stop": ["<stop>"]}
    assert t.sampling_params(fake, 100, ["<stop>"], "k20") == {  # Qwen3.5-397B's shipped sampling
        "max_tokens": 100, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "stop": ["<stop>"]}
    with pytest.raises(ValueError):
        t.sampling_params(fake, 100, [], "k30")


def run_python(code: str, **env) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120,
                          env={**os.environ, **env})


def test_k20_reaches_both_modes():
    code = ("from glm53 import run as g; import json; N = 'qwen35-v3-r11-off-pool-base'; "
            "print(json.dumps([g.config(N, '', 'off', 1.0)['sampling'], g.config(N, '', 'on', 1.0)['sampling']]))")
    out = run_python(code, QWEN35_SAMPLING="k20")
    assert out.returncode == 0, out.stderr[-500:]
    off, on = json.loads(out.stdout.strip().splitlines()[-1])
    for cfg in (off, on):
        assert cfg["top_k"] == 20 and cfg["top_p"] == 0.95 and cfg["temperature"] == 0.6
    assert on["max_tokens"] != off["max_tokens"]


def test_bad_value_and_other_family_stop():
    assert run_python("import glm53.run", QWEN35_SAMPLING="k30").returncode != 0
    assert run_python("import train.task_requests", QWEN35_SAMPLING="k20", MEASURE_MODEL="glm54").returncode != 0


def test_shipped_values_in_every_path():
    """Under the switch every sampling path sends temperature 0.6, top_k 20, top_p 0.95 (Qwen3.5-397B's
    generation_config.json); measure/run.py's guard refuses the cut values at temperature 1.0."""
    code = ("import json, measure.run as m, train.safety_search as s, glm53.run as g, nous.general as ng, "
            "nous.tasks_eval as te, train.task_requests as t\n"
            "print(json.dumps([m.SAMPLING_CUT, s.SAMPLING_CUT, g.SAMPLING_CUT, ng.shipped_cut(), te.shipped_cut(), t.CUTS['k20'],"
            " {k: m.SAMPLING[k] for k in ('temperature', 'top_p', 'top_k')}]))")
    out = run_python(code, QWEN35_SAMPLING="k20")
    assert out.returncode == 0, out.stderr[-800:]
    for cut in json.loads(out.stdout.strip().splitlines()[-1]):
        assert cut == {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
    import measure.run as m
    with pytest.raises(SystemExit):  # temperature 1.0 with both cuts is neither sampling here
        m.check_sampling_name("qwen35-base-k20-p145x3", {"temperature": 1.0, "top_p": 0.95, "top_k": 20})
    m.check_sampling_name("qwen35-base-k20-p145x3", {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 9})


def test_bootstrap_names_need_the_shipped_sampling():
    """The bootstrap step's runs (glm53/v2_stage_a.py, glm53.run::safety) are sampled at the shipped
    sampling only: refused without the switch, accepted with it, in both modes of every pilot variant."""
    import measure.run as m
    shipped = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
    names = ("qwen35-v2-anchor-off", "qwen35-v2-pilot-on-sys", "qwen35-v2-closed", "qwen35-v2-notes2", "qwen35-safety")
    for name in names:
        with pytest.raises(SystemExit):
            m.check_sampling_name(name, {"temperature": 1.0, "top_p": 1.0, "max_tokens": 9})
        m.check_sampling_name(name, shipped)
    with pytest.raises(SystemExit):  # Qwen3.5-397B: no qwen35-* run at the standard sampling (2026-12-08)
        m.check_sampling_name("qwen35-safety-x", {"temperature": 1.0, "top_p": 1.0})
    with pytest.raises(SystemExit):  # nor at the shipped sampling under a name without k20 that is not training data
        m.check_sampling_name("qwen35-safety-x", shipped)
    with pytest.raises(SystemExit):  # nor an untagged gate run
        m.check_sampling_name("qwen35-base-off", {"temperature": 1.0, "top_p": 1.0})
    m.check_sampling_name("val52-qwen35-sft-off", {"temperature": 1.0, "top_p": 1.0})  # the GLM part's own settings
    code = ("import json; from glm53 import v2_stage_a as a\n"
            "print(json.dumps([a.config_for(f'qwen35-v2-pilot-{v}', v, 1.0)['sampling'] for v in a.VARIANTS]))")
    out = run_python(code, QWEN35_SAMPLING="k20")
    assert out.returncode == 0, out.stderr[-800:]
    configs = json.loads(out.stdout.strip().splitlines()[-1])
    assert len(configs) == 4 and len({c["max_tokens"] for c in configs}) == 2
    for cfg in configs:
        assert {k: cfg[k] for k in shipped} == shipped
    out = run_python("from glm53 import v2_stage_a as a; a.config_for('qwen35-v2-closed', 'off', 1.0)")
    assert out.returncode != 0 and "shipped sampling" in out.stderr


def test_bootstrap_reads_only_shipped_runs(monkeypatch):
    """The steps of glm53/v2_stage_a.py that read answers check each run's recorded sampling first."""
    from glm53 import v2_stage_a as a

    files = {"measure/qwen35-v2-closed/run.json": {"sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20}},
             "measure/qwen35-v2-notes/run.json": {"sampling": {"temperature": 1.0, "top_p": 1.0}},
             "measure/qwen35-safety/run.json": {"sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}}}

    class Vol:
        def read_file(self, path):
            if path not in files:
                raise FileNotFoundError(path)
            return [json.dumps(files[path]).encode()]

    monkeypatch.setattr(a, "SHARED", Vol())
    a.check_shipped("qwen35-v2-closed")
    for run in ("qwen35-v2-notes", "qwen35-safety", "qwen35-v2-closed2"):
        with pytest.raises(SystemExit):
            a.check_shipped(run)


def test_gate_reads_the_temperature():
    """qwen35/v3_gate.py: a run or row is "k20" only with temperature 0.6 as well."""
    sys.path.insert(0, str(ROOT / "qwen35"))
    import v3_gate as vg
    assert vg.recorded_sampling({"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 9}) == "k20"
    assert vg.recorded_sampling({"temperature": 0.6, "top_p": 0.95, "top_k": 20}) == "k20"
    assert vg.recorded_sampling({"temperature": 1.0, "top_p": 0.95, "top_k": 20}) not in ("", "k20")
    assert vg.recorded_sampling({"temperature": 1.0, "top_p": 1.0, "max_tokens": 9}) == ""
    assert vg.recorded_sampling(None) == ""
