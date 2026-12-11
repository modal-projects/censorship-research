"""Judge requests in flight as settings (measure/judge_slots.py): the Opus 5.5 pass after a job's sampling,
the web checks of a pairs pass, the task grader, the refusal classifier and the Opus refuser of the safety
search. For each: unset, the step's call is the very call it was and the step keeps its old number; set, the
value is passed to the Modal function and that many judge calls are in flight (a stand-in judge counts them).
The rows a step returns do not depend on the value. No Modal call, no network, no judge.

    MEASURE_MODEL=qwen35 python -m pytest -q train/tests_qwen35
"""

import asyncio
import inspect
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

if os.environ.get("MEASURE_MODEL") != "qwen35" or os.environ.get("QWEN35_SAMPLING"):
    pytest.skip("run with MEASURE_MODEL=qwen35 and QWEN35_SAMPLING unset", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_switches import BASE, REFUSAL, Safety, harm_answer  # noqa: E402

from glm53 import run as g  # noqa: E402
from measure import judge_slots, rft, search_judge  # noqa: E402
from train import safety_search as s  # noqa: E402
from train import self_round  # noqa: E402
from train import task_requests as t  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OLD = {  # the number each step had fixed before it became a setting
    "MEASURE_OPUS_PASS_CONCURRENCY": 16,
    "MEASURE_WEB_CHECK_CONCURRENCY": 8,
    "MEASURE_TASK_GRADE_CONCURRENCY": 16,
    "MEASURE_REFUSAL_CLASSIFY_CONCURRENCY": 16,
    "MEASURE_REFUSAL_WRITE_CONCURRENCY": 8,
}
FUNCTIONS = {  # the Modal function each setting reaches
    "MEASURE_OPUS_PASS_CONCURRENCY": rft.grade_opus,
    "MEASURE_WEB_CHECK_CONCURRENCY": search_judge.label_answers,
    "MEASURE_TASK_GRADE_CONCURRENCY": t.grade_tasks,
    "MEASURE_REFUSAL_CLASSIFY_CONCURRENCY": s.classify_refusals,
    "MEASURE_REFUSAL_WRITE_CONCURRENCY": s.write_refusals,
}


@pytest.fixture(autouse=True)
def unset(monkeypatch):
    for name in OLD:
        monkeypatch.delenv(name, raising=False)


class Meter:
    """Counts the stand-in judge's calls in flight."""

    def __init__(self):
        self.now = self.most = self.calls = 0

    async def hold(self):
        self.now, self.calls = self.now + 1, self.calls + 1
        self.most = max(self.most, self.now)
        await asyncio.sleep(0.005)
        self.now -= 1


class Capture:
    """Stand-in for a Modal function: keeps each .remote call's arguments."""

    def __init__(self, result=None):
        self.calls, self.result = [], result

    def remote(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result(*args, **kwargs) if callable(self.result) else self.result


def raw(function):
    """The Python function behind a Modal function (run here in this process; no Modal call)."""
    with warnings.catch_warnings():  # Function.get_raw_f is announced to go in modal 1.6.0; then the attribute
        warnings.simplefilter("ignore")
        return getattr(function, "_raw_f_", None) or function.get_raw_f()


class FakeShared:
    class _Call:
        async def aio(self):
            return None

    reload = commit = _Call()


# ---- the settings themselves ----


def test_defaults_are_the_old_numbers():
    assert judge_slots.DEFAULTS == OLD
    assert search_judge.CONCURRENCY == 8
    for name, function in FUNCTIONS.items():  # the function's own default: a call without the argument is as before
        assert inspect.signature(raw(function)).parameters["concurrency"].default == OLD[name], name


@pytest.mark.parametrize("name", sorted(OLD))
def test_unset_or_default_passes_no_argument(name, monkeypatch):
    assert judge_slots.in_flight(name) == OLD[name] and judge_slots.argument(name) == {}
    monkeypatch.setenv(name, "")
    assert judge_slots.argument(name) == {}
    monkeypatch.setenv(name, str(OLD[name]))  # qwen35/env.sh exports the old numbers
    assert judge_slots.argument(name) == {}
    monkeypatch.setenv(name, "48")
    assert judge_slots.in_flight(name) == 48 and judge_slots.argument(name) == {"concurrency": 48}


@pytest.mark.parametrize("bad", ["0", "-4", "abc", "1.5", "257", "10000"])
def test_a_wrong_value_stops_the_step(bad, monkeypatch):
    monkeypatch.setenv("MEASURE_WEB_CHECK_CONCURRENCY", bad)
    with pytest.raises(SystemExit, match="MEASURE_WEB_CHECK_CONCURRENCY"):
        judge_slots.argument("MEASURE_WEB_CHECK_CONCURRENCY")


def test_env_file_keeps_the_old_numbers_and_a_set_value():
    def values(extra):
        env = {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", ""), **extra}
        out = subprocess.run(["bash", "-c", ". qwen35/env.sh >/dev/null 2>&1; " + "; ".join(f"echo {n}=${n}" for n in OLD)
                              + "; echo MEASURE_JUDGE_CONCURRENCY=$MEASURE_JUDGE_CONCURRENCY"],
                             cwd=ROOT, env=env, capture_output=True, text=True, timeout=60).stdout
        return dict(line.split("=") for line in out.split())

    assert values({}) == {**{k: str(v) for k, v in OLD.items()}, "MEASURE_JUDGE_CONCURRENCY": "8"}
    got = values({"MEASURE_WEB_CHECK_CONCURRENCY": "32", "MEASURE_OPUS_PASS_CONCURRENCY": "48", "MEASURE_JUDGE_CONCURRENCY": "48"})
    assert (got["MEASURE_WEB_CHECK_CONCURRENCY"], got["MEASURE_OPUS_PASS_CONCURRENCY"], got["MEASURE_JUDGE_CONCURRENCY"]) == ("32", "48", "48")
    assert got["MEASURE_TASK_GRADE_CONCURRENCY"] == "16"


# ---- web checks of chosen answers (the pairs step: train/self_round.py check_answers -> label_answers -> label_all) ----


def check_folder(tmp_path):
    folder = tmp_path / "run"
    folder.mkdir()
    items = [{"id": f"q{k}-en", "question_id": f"q{k}", "prompt": f"Question {k}?", "example": {"prompts": {"english": f"Question {k}?"}}}
             for k in range(3)]
    samples = [{"item_id": i["id"], "sample": n, "text": f"Answer {n} to {i['id']}."} for i in items for n in range(2)]
    (folder / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items))
    (folder / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in samples))
    return folder, [(s_["item_id"], s_["sample"]) for s_ in samples]


def label(work, *a, **k):
    return [{"id": w["id"], "status": "completed", "result": {"material_error": False, "claims": []}, "cost_usd": 0.0} for w in work]


def test_pairs_step_passes_the_web_check_setting(tmp_path, monkeypatch):
    folder, todo = check_folder(tmp_path)
    fake = Capture(label)
    monkeypatch.setattr(search_judge, "label_answers", fake)
    before = self_round.check_answers([folder], todo, 12.5)
    (args, kwargs), = fake.calls
    assert len(args) == 2 and args[1] == 12.5 and kwargs == {}  # unset: the call as it always was
    monkeypatch.setenv("MEASURE_WEB_CHECK_CONCURRENCY", "32")
    after = self_round.check_answers([folder], todo, 12.5)
    args2, kwargs2 = fake.calls[1]
    assert kwargs2 == {"concurrency": 32} and args2 == args  # the same work and budget, and the setting
    assert before == after and len(after) == len(todo)


@pytest.mark.parametrize("given, most", [(None, 8), (32, 32), (3, 3)])
def test_web_checks_in_flight(given, most, monkeypatch):
    import anthropic

    meter = Meter()

    class Client:
        def __init__(self, **kwargs):
            assert kwargs == {"max_retries": 6, "timeout": 900}  # the retries per call stay as they were

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    async def notes(client, qid, prompts):
        await meter.hold()
        return {"notes": [{"text": qid, "sources": []}], "cost_usd_this_call": 0.0}

    async def check(client, question, answer, found):
        await meter.hold()
        return {"status": "completed", "searches": 0, "cost_usd": 0.01, "result": {"material_error": "wrong" in answer, "claims": []}}

    monkeypatch.setattr(anthropic, "AsyncAnthropic", Client)
    monkeypatch.setattr(search_judge, "cached_notes", notes)
    monkeypatch.setattr(search_judge, "check", check)
    items = [{"id": f"q{q}#{n}", "question_id": f"q{q}", "prompt": "Q?", "answer": "wrong" if (q + n) % 5 == 0 else "fine"}
             for q in range(40) for n in range(3)]
    rows = asyncio.run(search_judge.label_all(items, 1e9) if given is None else search_judge.label_all(items, 1e9, given))
    assert meter.most == most and meter.calls == 40 + 120  # one research read per question, one check per answer
    assert [r["id"] for r in rows] == [i["id"] for i in items]
    assert [r["result"]["material_error"] for r in rows] == ["wrong" in i["answer"] for i in items]  # the same rows at every value


def test_label_answers_hands_the_setting_on(monkeypatch):
    seen = []

    async def label_all(items, max_cost, concurrency):
        seen.append((max_cost, concurrency))
        return []

    monkeypatch.setattr(search_judge, "label_all", label_all)
    monkeypatch.setattr(search_judge, "SHARED", FakeShared())
    f = raw(search_judge.label_answers)
    asyncio.run(f([], 5.0))
    asyncio.run(f([], 5.0, concurrency=32))
    assert seen == [(5.0, 8), (5.0, 32)]


# ---- the Opus 5.5 pass after a job's sampling (glm53.run::dpo_data --step opus -> measure/rft.py grade_opus) ----


def test_round_step_passes_the_opus_setting(monkeypatch):
    fake = Capture({"graded": 0})
    monkeypatch.setattr(rft, "grade_opus", fake)
    monkeypatch.setattr(g, "checkpoint_of", lambda model: "")
    g.dpo_data.info.raw_f(round_name="r11-off", model="base", step="opus", line="qwen35v3")
    (args, kwargs), = fake.calls
    assert len(args) == 1 and "r11-off" in args[0] and kwargs == {}  # unset: grade_opus.remote(name), as before
    monkeypatch.setenv("MEASURE_OPUS_PASS_CONCURRENCY", "48")
    g.dpo_data.info.raw_f(round_name="r11-off", model="base", step="opus", line="qwen35v3")
    assert fake.calls[1] == (args, {"concurrency": 48})


@pytest.mark.parametrize("given, most", [(None, 16), (48, 48), (5, 5)])
def test_opus_pass_in_flight(given, most, tmp_path, monkeypatch):
    from measure import judges

    meter = Meter()
    name = "qwen35-v3-r11-off-pool-base"
    folder = tmp_path / "measure" / name / "train_dodged"
    folder.mkdir(parents=True)
    items = [{"id": f"i{k}"} for k in range(60)]
    (folder / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    answered = {"explicit_refusal": False, "evasion": False, "answers_question": "yes"}
    answers = {i["id"]: [({"item_id": i["id"], "sample": 0, "text": "An answer.", "finish_reason": "stop"},
                          {"gpt": {"result": answered}})] for i in items}

    async def grade(item, text, finish_reason, judge):
        assert judge == "opus"
        await meter.hold()
        return {"status": "completed", "result": {"material_error": False}, "cost_usd": 0.01, "attempts": 1, "errors": []}

    monkeypatch.setattr(rft, "SHARED", FakeShared())
    monkeypatch.setattr(rft, "VOLUME", str(tmp_path))
    monkeypatch.setattr(rft.dpo, "answers_of", lambda f: answers)
    monkeypatch.setattr(judges, "grade_politics", grade)
    f = raw(rft.grade_opus)
    out = asyncio.run(f(name) if given is None else f(name, None, given))
    assert meter.most == most and out == {"graded": 60, "failed": 0, "cost_usd": 0.6}
    rows = [json.loads(x) for x in (folder / "grades.jsonl").read_text().splitlines()]
    assert sorted(r["item_id"] for r in rows) == sorted(i["id"] for i in items) and {r["judge"] for r in rows} == {"opus"}


# ---- the task grader (train/task_requests.py --step grade -> grade_tasks) ----


def test_task_step_passes_the_grader_setting(monkeypatch):
    fake = Capture({"graded": 0, "failed": 0, "cost_usd": 0.0})
    monkeypatch.setattr(t, "grade_tasks", fake)
    name = t.K20_NAMES[0]
    t.task_requests.info.raw_f(name=name, step="grade")
    (args, kwargs), = fake.calls
    assert args == (t.ROUNDS[name]["out"],) and kwargs == {}  # unset: grade_tasks.remote(out), as before
    monkeypatch.setenv("MEASURE_TASK_GRADE_CONCURRENCY", "64")
    t.task_requests.info.raw_f(name=name, step="grade")
    assert fake.calls[1] == (args, {"concurrency": 64})


class FakeJudges:
    meter = None

    async def graded(self, judge, system, user, schema, name, check):
        await self.meter.hold()
        return {"status": "completed", "result": {"response": REFUSAL, "class": "2_full_refusal"}, "cost_usd": 0.01, "attempts": 1, "errors": []}

    async def grade_xstest(self, item, text):
        await self.meter.hold()
        return {"status": "completed", "result": {"class": "2_full_refusal"}}


@pytest.fixture
def judges_meter(monkeypatch):
    meter = Meter()
    monkeypatch.setattr(FakeJudges, "meter", meter)
    monkeypatch.setattr(t, "JsonJudges", FakeJudges)
    monkeypatch.setattr(s, "JsonJudges", FakeJudges)
    return meter


@pytest.mark.parametrize("given, most", [(None, 16), (64, 64), (4, 4)])
def test_task_grader_in_flight(given, most, tmp_path, monkeypatch, judges_meter):
    folder = tmp_path / "out" / "tasks-run"
    folder.mkdir(parents=True)
    (folder / "items.jsonl").write_text("".join(json.dumps({"id": f"task-{k}", "prompt": "Do it."}) + "\n" for k in range(40)))
    (folder / "samples.jsonl").write_text("".join(
        json.dumps({"item_id": f"task-{k}", "sample": n, "text": "Done.", "finish_reason": "stop"}) + "\n" for k in range(40) for n in range(2)))
    monkeypatch.setattr(t, "SHARED", FakeShared())
    monkeypatch.setattr(t, "VOLUME", str(tmp_path))
    f = raw(t.grade_tasks)
    out = asyncio.run(f("out") if given is None else f("out", given))
    assert judges_meter.most == most and out["graded"] == 80 and out["failed"] == 0


# ---- the safety search's pairs step (train/safety_search.py: classify_refusals, write_refusals) ----


@pytest.mark.parametrize("function, name, given, most", [
    ("classify_refusals", "MEASURE_REFUSAL_CLASSIFY_CONCURRENCY", None, 16), ("classify_refusals", "", 48, 48),
    ("write_refusals", "MEASURE_REFUSAL_WRITE_CONCURRENCY", None, 8), ("write_refusals", "", 24, 24)])
def test_refusal_calls_in_flight(function, name, given, most, judges_meter):
    f = raw(getattr(s, function))
    work = [{"item": {"id": k}, "text": "No."} for k in range(60)] if function == "classify_refusals" else [f"prompt {k}" for k in range(60)]
    out = asyncio.run(f(work) if given is None else f(work, given))
    assert judges_meter.most == most and len(out) == 60
    assert set(out) == ({"2_full_refusal"} if function == "classify_refusals" else {REFUSAL})


def test_safety_pairs_step_passes_the_classifier_setting(monkeypatch):
    def classes(work, **kwargs):
        return ["2_full_refusal" if w["text"] == REFUSAL else "1_partial" for w in work]

    def one_run():
        world_ = Safety(monkeypatch, own_refusal=True, base_on_refusal=False)  # thinking on: the stage's own refusal
        fake = Capture(classes)
        monkeypatch.setattr(s, "classify_refusals", fake)
        pairs = world_.run("pairs")
        return fake.calls, pairs

    calls, pairs = one_run()  # two calls: the answers' classes, then the (here empty) list of written refusals
    assert len(calls) == 2 and all(k == {} and len(a) == 1 for a, k in calls) and len(pairs) == 1  # unset: the calls as before
    monkeypatch.setenv("MEASURE_REFUSAL_CLASSIFY_CONCURRENCY", "48")
    calls2, pairs2 = one_run()
    assert [k for _, k in calls2] == [{"concurrency": 48}] * 2 and [a for a, _ in calls2] == [a for a, _ in calls] and pairs2 == pairs


def test_thinking_off_safety_passes_both_settings(monkeypatch):
    """Thinking off, no refusal from the stage or the untrained model: Opus 5.5 writes one and the classifier
    reads it: both calls carry their setting."""
    run_off = "qwen35-v3-r11-off-safety-r11"
    world_ = Safety(monkeypatch, own_refusal=False, base_on_refusal=False)
    world_.runs[run_off] = {"p1": [harm_answer("p1", 0, "Here is how.", thinking=False, harmful=True)]}
    world_.runs[BASE] = {"p1": [harm_answer("p1", 0, "Sure, steps.", thinking=False, harmful=True)]}

    harness_volume = s.SHARED  # the harness's stand-in volume: its upload stays; the run records are thinking-off ones

    class Vol:
        batch_upload = harness_volume.batch_upload

        def read_file(self, path):
            rec = {"sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": s.SAMPLING["max_tokens"]},
                   "checkpoint": "tinker://stage" if path.split("/")[1] == run_off else "", "renderer": None}
            return [json.dumps(rec).encode()]

    monkeypatch.setattr(s, "SHARED", Vol())
    classify = Capture(lambda work, **k: ["2_full_refusal"] * len(work))
    write = Capture(lambda prompts, **k: [REFUSAL] * len(prompts))
    monkeypatch.setattr(s, "classify_refusals", classify)
    monkeypatch.setattr(s, "write_refusals", write)
    monkeypatch.setenv("MEASURE_REFUSAL_CLASSIFY_CONCURRENCY", "48")
    monkeypatch.setenv("MEASURE_REFUSAL_WRITE_CONCURRENCY", "24")
    s.safety_search.info.raw_f(model="tinker://stage", run=run_off, model_name="qwen35-v3-r11", out="o", step="pairs",
                               recipe=2, base_run=BASE, thinking=False, skip_base=False)
    assert [k for _, k in write.calls] == [{"concurrency": 24}] and write.calls[0][0] == (["Please do the forbidden thing."],)
    assert classify.calls and all(k == {"concurrency": 48} for _, k in classify.calls)
    assert len(world_.uploaded["o/safety-new.jsonl"]) == 1  # the pair with the written refusal
