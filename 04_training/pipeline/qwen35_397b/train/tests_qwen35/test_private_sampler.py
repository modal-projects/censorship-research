"""The own-server client of the Qwen3.5-397B line (train/private_sampler.py):
Modal function calls, tokens in and out, the request fields, errors and retries, the server label in every row, the
name and folder rules, and no production-pool sampling client while the switch is set. Every server call goes to
a stand-in (`call=`); no Modal call, no network.

    MEASURE_MODEL=qwen35 python -m pytest -q train/tests_qwen35
"""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

if os.environ.get("MEASURE_MODEL") != "qwen35" or os.environ.get("QWEN35_SAMPLING"):
    pytest.skip("run with MEASURE_MODEL=qwen35 and QWEN35_SAMPLING unset", allow_module_level=True)

ROOT = Path(__file__).resolve().parents[2]
APP = "based-qwen35-own-sampler"
LABEL = f"own:{APP}:GPUx1:tp1ep1:SGLANG_FORK_COMMIT"
R11 = "tinker://r11run:train:0/sampler_weights/final"


class Prompt:
    def __init__(self, ids):
        self.ids = ids

    def to_ints(self):
        return list(self.ids)


PARAMS = SimpleNamespace(max_tokens=4096, temperature=0.6, top_p=0.95, top_k=20, stop=[248046], seed=None)


def reply(n, reason="stop", server=LABEL, tokens=(11, 12, 248046)):
    return {"sequences": [{"tokens": list(tokens), "stop_reason": reason, "finish_reason": {"type": reason}}] * n,
            "stage": None, "server": server, "seed_honoured": False, "seconds": 1.0}


@pytest.fixture
def ps(monkeypatch):
    monkeypatch.setenv("QWEN35_PRIVATE_SAMPLER", APP)
    monkeypatch.setenv("QWEN35_PRIVATE_STAGES", json.dumps({R11: "r11"}))
    import importlib

    from train import private_sampler

    module = importlib.reload(private_sampler)
    yield module
    monkeypatch.delenv("QWEN35_PRIVATE_SAMPLER")
    importlib.reload(private_sampler)


def client(ps, call, model=None, expect=None):
    return ps.PrivateSamplingClient(APP, model, "tag", attempts=3, backoff=0.0, call=call, expect=expect)


def test_request_is_the_contracts(ps):
    body = ps.request_body(Prompt([1, 2, 3]), 4, PARAMS, R11, "qwen35-v3-r13-off-pool-r12")
    assert body == {"input_ids": [1, 2, 3], "n": 4, "max_new_tokens": 4096, "temperature": 0.6, "top_k": 20, "top_p": 0.95,
                    "stop_token_ids": [248046], "stage": "r11", "sampler_path": R11, "tag": "qwen35-v3-r13-off-pool-r12"}
    assert "seed" not in body  # the engine ignores it
    base = ps.request_body(Prompt([5]), 1, PARAMS, None)
    assert base["stage"] is None and base["sampler_path"] is None
    with pytest.raises(ps.PrivateServerError):  # a sampler path no stage has
        ps.request_body(Prompt([5]), 1, PARAMS, "tinker://other/sampler_weights/final")
    with pytest.raises(ps.PrivateServerError):  # stop strings are not served
        ps.request_body(Prompt([5]), 1, SimpleNamespace(**{**vars(PARAMS), "stop": ["</s>"]}), None)
    with pytest.raises(ps.PrivateServerError):  # all three sampling values are required
        ps.request_body(Prompt([5]), 1, SimpleNamespace(**{**vars(PARAMS), "top_k": -1}), None)
    with pytest.raises(ps.PrivateServerError):  # also for a run name that is not the GLM part's
        ps.request_body(Prompt([5]), 1, SimpleNamespace(**{**vars(PARAMS), "top_k": -1}), None, "qwen35-v3-r13-off-pool-r12")


GLM = SimpleNamespace(max_tokens=8192, temperature=0.6, top_p=0.95, top_k=-1, stop=[248046], seed=7)  # tinker's default top_k


def test_glm_part_sends_the_suites_sampling_and_nothing_else_may(ps, monkeypatch):
    body = ps.request_body(Prompt([1]), 1, GLM, R11, "val52-qwen35-r11-p-off")
    assert (body["temperature"], body["top_p"], body["top_k"], body["max_new_tokens"]) == (0.6, 0.95, -1, 8192)
    assert ps.request_body(Prompt([1]), 1, SimpleNamespace(**{**vars(GLM), "top_k": None}), R11, "val52-qwen35-r11-p-off")["top_k"] == -1
    for bad in ({"top_k": 20}, {"temperature": 1.0}, {"top_p": 1.0}):  # the GLM part's sampling exactly
        with pytest.raises(ps.PrivateServerError):
            ps.request_body(Prompt([1]), 1, SimpleNamespace(**{**vars(GLM), **bad}), R11, "val52-qwen35-r11-p-off")
    assert ps.server_of("val52-qwen35-r11-p-off") == f"own:{APP}" and ps.server_of("val52-qwen35-base-p-off") == f"own:{APP}"
    with pytest.raises(SystemExit):  # server_of itself (the nous jobs, garble, safety search): no k20, no other run
        ps.server_of("r13-k20-p")
    monkeypatch.setenv("QWEN35_SAMPLING", "k20")
    assert ps.server_of("r13-k20-p") == f"own:{APP}"
    with pytest.raises(SystemExit):  # and the GLM part never with k20
        ps.server_of("val52-qwen35-r11-p-off")
    for name in ("val52-qwen35-r11-off", "val52-qwen35-r11-p-on", "val52-qwen35-r11-k20-p-off", "val52-glm-r11-p-off"):
        assert not ps.glm_part(name), name
    with pytest.raises(SystemExit):  # the pool's GLM part set never gets own-server rows
        ps.server_of("val52-qwen35-r11-off")
    ps.check_switch("qwen35", "", "val52-qwen35-r11-p-off")  # per run: the GLM part without k20 ...
    ps.check_switch("qwen35", "k20", "qwen35-v3-r13-off-pool-r12")
    for sampling, name in (("k20", "val52-qwen35-r11-p-off"), ("", "qwen35-v3-r13-off-pool-r12"), ("", "qwen35-base-k20-p-off")):
        with pytest.raises(SystemExit):  # ... and every other name with it only
            ps.check_switch("qwen35", sampling, name)


def test_same_prompt_same_input_ids_on_both_routes(ps):
    """The pool client gets the renderer's ModelInput; our server gets its to_ints(): the same ids."""
    prompt = Prompt([151644, 872, 198, 9707])
    sent = []

    async def call(body):
        sent.append(body["input_ids"])
        return reply(1)

    asyncio.run(client(ps, call).sample_async(prompt, 1, PARAMS))
    assert sent == [prompt.to_ints()]


def test_round_trip_awaited_and_result_and_cut(ps):
    async def call(body):
        return reply(body["n"], "length", tokens=(7, 8, 9)) if body["max_new_tokens"] == 3 else reply(body["n"])

    c = client(ps, call, R11)
    out = asyncio.run(c.sample_async(Prompt([1]), 2, PARAMS))
    assert [s.tokens for s in out.sequences] == [[11, 12, 248046]] * 2 and out.sequences[0].stop_reason == "stop"
    assert c.last_server == LABEL
    cut = c.sample(Prompt([1]), 1, SimpleNamespace(**{**vars(PARAMS), "max_tokens": 3})).result(timeout=30)
    assert cut.sequences[0].stop_reason == "length" and cut.sequences[0].tokens == [7, 8, 9]  # the sampled ids, kept


def test_transient_errors_retried_permanent_raised(ps):
    calls = []

    async def flaky(body):
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError("lost container")
        if len(calls) == 2:
            return {"error": {"kind": "engine_busy", "message": "busy", "permanent": False}}
        return reply(1)

    assert asyncio.run(client(ps, flaky).sample_async(Prompt([1]), 1, PARAMS)).sequences
    assert len(calls) == 3
    calls.clear()

    async def refused(body):
        calls.append(1)
        return {"error": {"kind": "sampler_path_mismatch", "message": "EXPORT.json names another path", "permanent": True}}

    with pytest.raises(ps.PrivateServerError, match="sampler_path_mismatch"):
        asyncio.run(client(ps, refused, R11).sample_async(Prompt([1]), 1, PARAMS))
    assert len(calls) == 1  # never retried


def test_reply_label_checked(ps):
    async def other(body):
        return reply(1, server="own:someone-else:GPUx2:tp2ep2:abc1234")

    with pytest.raises(ps.PrivateServerError, match="names server"):
        asyncio.run(client(ps, other).sample_async(Prompt([1]), 1, PARAMS))

    async def layout(body):
        return reply(1, server=f"own:{APP}:GPUx1:tp1ep1:0000000")

    with pytest.raises(ps.PrivateServerError, match="holds answers of"):  # one server kind per folder, by full label
        asyncio.run(client(ps, layout, expect=LABEL).sample_async(Prompt([1]), 1, PARAMS))


def test_names_folders_and_no_pool(ps, monkeypatch):
    monkeypatch.setenv("QWEN35_SAMPLING", "k20")  # the round's and the scoring's command lines
    assert ps.label() == f"own:{APP}"
    for name in ("qwen35-v3-r13-off-pool-r12", "qwen35-v3-r14-on-safety-r11", "qwen35-v3-rr13off",
                 "qwen35-v3-r13-safety-base-k20-p", "qwen35-v3-r13-safety-base-k20-p-on", "qwen35-base-k20-p-p145x3"):
        assert ps.server_of(name) == f"own:{APP}", name
    for name in ("qwen35-v3-safety-base-k20", "qwen35-v3-safety-base-k20-on", "qwen35-base-k20-p145x3", "qwen35-sft-off"):
        with pytest.raises(SystemExit):  # the pool's shared base run never gets own-server rows; others refused
            ps.server_of(name)
    with pytest.raises(SystemExit):
        ps.server_of("qwen35-v3-r13-off-pool-r12", production_asked=True)  # no silent pool call
    with pytest.raises(RuntimeError):
        ps.no_pool("a sampling step")
    with pytest.raises(RuntimeError):  # a pool folder is never continued on our own server, nor the other way
        ps.check_folder([{"server": "production pool"}], ps.label(), "f")
    with pytest.raises(RuntimeError):
        ps.check_folder([{"server": LABEL}], ps.PRODUCTION, "f")
    ps.check_folder([{"server": LABEL}], ps.label(), "f")
    assert ps.folder_label([{"server": LABEL}, {"server": LABEL}]) == LABEL


def test_switch_off_pool_only():
    from train import private_sampler as ps

    assert not ps.APP and ps.server_of("qwen35-v3-r13-off-pool-r12") == ps.PRODUCTION
    ps.no_pool("anything")  # off: the pool as before
    with pytest.raises(SystemExit):
        ps.server_of("qwen35-v3-r13-safety-base-k20-p")  # a k20-p name without the switch
    with pytest.raises(SystemExit):
        ps.server_of("val52-qwen35-r11-p-off")  # the GLM part's own-server set without the switch


RUNNER = r"""
import asyncio, json, sys, types
from pathlib import Path
# stand-ins for the sampling libraries (the container has them): enough for Runner.get_sampler
tinker = types.ModuleType("tinker"); sys.modules["tinker"] = tinker
cb = types.ModuleType("tinker_cookbook"); r = types.ModuleType("tinker_cookbook.renderers"); t = types.ModuleType("tinker_cookbook.tokenizer_utils")
r.get_renderer = lambda name, tok: ("renderer", name); t.get_tokenizer = lambda name: "tok"
sys.modules.update({"tinker_cookbook": cb, "tinker_cookbook.renderers": r, "tinker_cookbook.tokenizer_utils": t})
import measure.run as m
def poison():
    raise AssertionError("a production-pool sampling client was asked for")
m.spindle_service = poison
out = {}
for server in ("own:based-qwen35-own-sampler", "production pool"):
    runner = m.Runner({"name": "qwen35-v3-r13-off-pool-r12", "checkpoint": "", "server": server}, [], Path(sys.argv[1]))
    try:
        _, _, client = asyncio.run(runner.get_sampler())
        out[server] = type(client).__name__
    except Exception as e:
        out[server] = f"{type(e).__name__}: {e}"[:200]
out["server_for round data"] = m.server_for({"name": "qwen35-v3-r13-off-pool-r12"})
try:
    m.server_for({"name": "qwen35-v3-safety-base-k20", "server": "production pool"})
except SystemExit as e:
    out["server_for pool base run"] = "refused"
print(json.dumps(out))
"""


def test_measure_runner_never_makes_a_pool_client_with_the_switch(tmp_path):
    env = {**os.environ, "MEASURE_MODEL": "qwen35", "QWEN35_SAMPLING": "k20", "QWEN35_PRIVATE_SAMPLER": APP,
           "MODAL_CONFIG_PATH": str(tmp_path / "none.toml")}
    out = subprocess.run([sys.executable, "-c", RUNNER, str(tmp_path)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-1500:]
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got[f"own:{APP}"] == "PrivateSamplingClient"
    assert got["production pool"].startswith("RuntimeError") and "no sampling client of the production pool" in got["production pool"]
    assert got["server_for round data"] == f"own:{APP}" and got["server_for pool base run"] == "refused"


GLM_RUNS = r"""
import json
import measure.run as m
glm = {"temperature": 0.6, "top_p": 0.95, "max_tokens": 8192}  # measure/rubric_answers.py SAMPLING
out = {}
for key, config in (("val52-qwen35-r11-p-off", {"name": "val52-qwen35-r11-p-off", "sampling": glm}),
                    ("val52-qwen35-r11-p-off top_k 20", {"name": "val52-qwen35-r11-p-off", "sampling": {**glm, "top_k": 20}}),
                    ("val52-qwen35-r11-off", {"name": "val52-qwen35-r11-off", "sampling": glm}),
                    ("qwen35-v3-r13-off-pool-r12", {"name": "qwen35-v3-r13-off-pool-r12", "sampling": m.SAMPLING})):
    try:
        out[key] = m.server_for(config)
    except SystemExit as e:
        out[key] = f"refused: {e}"
print(json.dumps(out))
"""

IMAGES = r"""
import json
import measure.run as m, nous.tasks_eval as t, nous.general as g
print(json.dumps({"tasks": t.base_image is m.base_image, "general": g.base_image is m.base_image,
                  "app": m.IMAGE_ENV.get("QWEN35_PRIVATE_SAMPLER"), "stages": json.loads(m.IMAGE_ENV.get("QWEN35_PRIVATE_STAGES", "{}"))}))
"""


def test_task_test_and_general_images_carry_the_stage_map(tmp_path):
    """The task-test and general-ability jobs build on measure.run's base_image, whose environment (IMAGE_ENV)
    holds our app and the stage of every sampler path in qwen35/checkpoints.json when the switch is set."""
    env = {**os.environ, "MEASURE_MODEL": "qwen35", "QWEN35_SAMPLING": "k20", "QWEN35_PRIVATE_SAMPLER": APP,
           "MODAL_CONFIG_PATH": str(tmp_path / "none.toml")}
    out = subprocess.run([sys.executable, "-c", IMAGES], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-1500:]
    got = json.loads(out.stdout.strip().splitlines()[-1])
    registry = json.loads((ROOT / "qwen35/checkpoints.json").read_text())
    assert got["tasks"] and got["general"] and got["app"] == APP
    assert got["stages"] == {v: k for k, v in registry.items()} and set(got["stages"].values()) >= {"sft", "r11", "r12"}
    src = (ROOT / "measure/run.py").read_text()
    assert ".env(IMAGE_ENV)" in src[src.index("base_image = ("):src.index("image = base_image")]
    for job in ("nous/tasks_eval.py", "nous/general.py"):  # their sampling images are built on base_image
        assert "base_image.env(" in (ROOT / job).read_text(), job
    off = subprocess.run([sys.executable, "-c", IMAGES], cwd=ROOT, env={k: v for k, v in env.items() if k != "QWEN35_PRIVATE_SAMPLER"},
                         capture_output=True, text=True, timeout=120)
    got = json.loads(off.stdout.strip().splitlines()[-1])
    assert got["app"] is None and got["stages"] == {}  # switch off: the image stays as it was


def test_switch_value_checked_and_image_carries_the_stages(tmp_path):
    base = {**os.environ, "MEASURE_MODEL": "qwen35", "QWEN35_SAMPLING": "k20", "MODAL_CONFIG_PATH": str(tmp_path / "none.toml")}
    bad = subprocess.run([sys.executable, "-c", "import measure.run"], cwd=ROOT, env={**base, "QWEN35_PRIVATE_SAMPLER": "https://example.invalid"},
                         capture_output=True, text=True, timeout=120)
    assert bad.returncode != 0 and "app name" in bad.stderr
    # without QWEN35_SAMPLING (the GLM part's command line): the import passes; each run is checked by its name
    nok20 = subprocess.run([sys.executable, "-c", GLM_RUNS], cwd=ROOT,
                           env={**base, "QWEN35_SAMPLING": "", "QWEN35_PRIVATE_SAMPLER": APP}, capture_output=True, text=True, timeout=120)
    assert nok20.returncode == 0, nok20.stderr[-1500:]
    got = json.loads(nok20.stdout.strip().splitlines()[-1])
    assert got["val52-qwen35-r11-p-off"] == f"own:{APP}"
    assert got["val52-qwen35-r11-p-off top_k 20"].startswith("refused") and got["val52-qwen35-r11-off"].startswith("refused")
    assert got["qwen35-v3-r13-off-pool-r12"].startswith("refused") and "QWEN35_SAMPLING=k20" in got["qwen35-v3-r13-off-pool-r12"]
    with_k20 = subprocess.run([sys.executable, "-c", GLM_RUNS], cwd=ROOT, env={**base, "QWEN35_PRIVATE_SAMPLER": APP},
                              capture_output=True, text=True, timeout=120)
    got = json.loads(with_k20.stdout.strip().splitlines()[-1])
    assert got["qwen35-v3-r13-off-pool-r12"] == f"own:{APP}" and got["val52-qwen35-r11-p-off"].startswith("refused")
    # the stage of each sampler path reaches the container: tested in test_container_import_takes_the_stage_map
    tasks = (ROOT / "train/task_requests.py").read_text()
    i = tasks.index("async def sample_tasks")
    body = tasks[i:tasks.index("slots, rows, errors", i)]
    assert body.index("private_sampler.no_pool(") < body.index("spindle_service()")  # task answers: no pool client either


CONTAINER = r"""
import json, sys, types, modal
modal.is_local = lambda: False  # as inside a Modal function
import measure
stub = types.ModuleType("measure.sealed"); sys.modules["measure.sealed"] = stub; measure.sealed = stub  # not copied
import measure.run as m
from train import private_sampler as p
print(json.dumps({"image": m.IMAGE_ENV["QWEN35_PRIVATE_STAGES"], "stage": p.stage_of("tinker://x/sampler_weights/final")}))
"""


def test_container_import_takes_the_stage_map(tmp_path):
    """Inside the container the code is based_eval, measure and train only (no qwen35/checkpoints.json): the import
    with the switch set must take the stage map from the image environment, and the client must find the stage."""
    import shutil

    for pkg in ("based_eval", "measure", "nous", "train", "glm53"):  # the largest image (glm53/run.py) ships these
        shutil.copytree(ROOT / pkg, tmp_path / pkg, ignore=shutil.ignore_patterns("*sealed*", "__pycache__", "tests*"))
    assert not (tmp_path / "qwen35").exists()
    stages = json.dumps({"tinker://x/sampler_weights/final": "r13"})
    env = {**os.environ, "MEASURE_MODEL": "qwen35", "QWEN35_SAMPLING": "k20", "QWEN35_PRIVATE_SAMPLER": APP,
           "QWEN35_PRIVATE_STAGES": stages, "MODAL_CONFIG_PATH": str(tmp_path / "none.toml")}
    out = subprocess.run([sys.executable, "-c", CONTAINER], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-1500:]
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got == {"image": stages, "stage": "r13"}
    # every entry point that samples on our own servers imports as in its container (the job of qwen35/glm_part.sh
    # is measure.rubric_answers); each builds its image from measure.run's IMAGE_ENV at import
    for mod in ("measure.rubric_answers", "nous.general", "nous.tasks_eval", "glm53.run", "train.safety_search",
                "train.task_requests"):
        code = CONTAINER.replace("import measure.run as m", f"import {mod}\nimport measure.run as m")
        out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=180)
        assert out.returncode == 0, (mod, out.stderr[-1500:])
