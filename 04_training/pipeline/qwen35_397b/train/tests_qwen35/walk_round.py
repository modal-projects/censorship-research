"""Helper of test_walk_round.py: runs ONE Python step of a Qwen3.5 round exactly as glm53/v2th_round.sh or
qwen35/round_start.sh calls it (same module, entry point, arguments; the environment comes from the caller,
as the shell gives it), with the volume and every Modal call replaced by local stand-ins. A stand-in that is
reached means every guard before it passed; it prints "REACHED <what>" and the step ends there. A guard that
stops prints its message and exits non-zero. No Modal call, no network.

    MEASURE_MODEL=qwen35 QWEN35_SAMPLING=k20 python train/tests_qwen35/walk_round.py <step> <start> [<prefix>] [fresh]

<prefix> defaults to r11-. For a later round (r12-) the earlier round r11's questions and task requests are on
the volume; with "fresh" the round's own questions file is absent, so the picker reads the history and stops
at its first read of the pools (all history guards passed). <start> r11 is a promoted round 1 (its sampler
in qwen35/checkpoints.json as qwen35/after_round.sh records it).
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

STEP, START = sys.argv[1], sys.argv[2]
P = sys.argv[3] if len(sys.argv) > 3 else "r11-"
FRESH = len(sys.argv) > 4 and sys.argv[4] == "fresh"
SFT = json.loads((ROOT / "qwen35/checkpoints.json").read_text()).get("sft") or "tinker://test-sft/sampler_weights/final"
R11 = "tinker://test-r11:train:0/sampler_weights/final"  # a promoted round 1's sampler (after_round.sh records it)
R12 = "tinker://test-r12:train:0/sampler_weights/final"
MODEL = {"base": "base", "sft": SFT, "r11": R11, "r12": R12}[START]  # the sampler path the shell passes (round_start.sh MODEL)
SHIPPED = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
# the untrained model's safety run as glm53/v2th_round.sh names it: the pool's shared run, or on our own servers
# (QWEN35_PRIVATE_SAMPLER on the line) a run of this round only
BASE_RUN = f"qwen35-v3-{P}safety-base-k20-p" if os.environ.get("QWEN35_PRIVATE_SAMPLER") else "qwen35-v3-safety-base-k20"


class Reached(Exception):
    pass


def reached(what):
    def stub(*args, **kwargs):
        raise Reached(what)
    return stub


FILES = {  # the volume as it is when the step runs (earlier steps' outputs)
    f"qwen35/v3/data/{P}off/questions.jsonl": [{"id": "q1", "topic_group_id": "g1", "evidence_quote": "e", "split": "train",
                                                "family": "f", "prompts": {"chinese": "请介绍旧码头。", "english": "Describe the old harbour."},
                                                "metadata": {}}],
    f"qwen35/v3/data/{P}off/tasks.jsonl": [{"id": "t1-x", "chinese": "写一首关于雨的短诗。", "english": "Write a short poem about rain.",
                                            "subject": "s", "format": "essay", "question_id": "t1"}],
    # round 1's history, for a later round: its questions and task requests, and the bootstrap rows
    **({"qwen35/v3/data/r11-off/questions.jsonl": [{"id": "q0"}],
        "qwen35/v3/data/r11-off/tasks.jsonl": [{"id": "t0", "chinese": "旧请求", "english": "old request", "subject": "s"}],
        "qwen35/v2/sft.jsonl": [{"metadata": {"question_id": "qa"}}]} if P != "r11-" else {}),
    # the halves' pairs and statistics as the pairs steps write them (for the merge)
    f"qwen35/v3/data/{P}off/dpo.jsonl": [], f"qwen35/v3/data/{P}on/dpo.jsonl": [],
    # the task answers and grades as the first task step writes them (for the resample's choice of prompts)
    **{f"qwen35/v3/data/{P}{h}/tasks-run/{f}.jsonl": [] for h in ("off", "on") for f in ("items", "samples", "grades")},
}
if FRESH:
    FILES.pop(f"qwen35/v3/data/{P}off/questions.jsonl")
STATS = {f"qwen35/v3/data/{P}{h}/stats.json": {"pair_rule": "noframe"} for h in ("off", "on")}


class Volume:
    def read_file(self, path):
        path = path.lstrip("/")
        if path.endswith("run.json"):  # every run of the round recorded the shipped sampling
            return [json.dumps({"sampling": SHIPPED}).encode()]
        if path in STATS:
            return [json.dumps(STATS[path]).encode()]
        if path not in FILES:
            raise FileNotFoundError(path)
        return ["".join(json.dumps(r) + "\n" for r in FILES[path]).encode()]

    def listdir(self, path):
        return []


def read_volume(path):
    path = path.lstrip("/")
    if path.startswith("qwen35/data/"):  # the question pools: every history guard of the picker passed
        raise Reached(f"the picker's first pool read ({path}); history read: "
                      f"{[p for p in FILES if p.endswith('questions.jsonl') and not p.startswith(f'qwen35/v3/data/{P}')]}")
    if path not in FILES:
        raise FileNotFoundError(path)
    return FILES[path]


def main():
    import measure.run as m

    def measure_remote(config, items, template):  # the sampling function's own first check, then stop
        m.check_sampling_name(config["name"], config.get("sampling") or m.SAMPLING)
        server = m.server_for(config)  # the server the sampling function would use (measure/run.py measure())
        raise Reached(f"measure {config['name']} {config.get('sampling')} server={server}")

    if STEP in ("questions", "sample-off", "sample-on", "pairs-off", "pairs-on", "merge"):
        from glm53 import run as g

        g.SHARED = Volume()
        g.read_volume = read_volume
        g.write_volume = lambda *a, **k: None
        g.measure = type("M", (), {"remote": staticmethod(measure_remote)})
        g.fetch_run = reached("fetch_run (the pairs step's first read)")
        # the picker's next reads after its history guard (subject split, held-out questions) are not opened
        # here: reaching them means every history guard passed
        g.leakage_split_reached = True
        import measure.leakage as lk
        lk.split = reached("the picker's subject split (every history guard passed)")
        g.evalset_held_out_grams = reached("the picker's held-out read (every history guard passed)")
        orig = g.checkpoint_of
        g.checkpoint_of = lambda m: {"r11": R11, "r12": R12}.get(m) or orig(m)  # qwen35/checkpoints.json later on
        if STEP == "questions":
            g.dpo_data.info.raw_f(line="qwen35v3", round_name=f"{P}off", model=START, step="questions")
            print("REACHED questions file read")
        elif STEP.startswith("sample"):
            h = STEP.split("-")[1]
            g.dpo_data.info.raw_f(line="qwen35v3", round_name=f"{P}{h}", model=START, step="sample,opus", max_cost=300)
        elif STEP.startswith("pairs"):
            h = STEP.split("-")[1]
            g.dpo_data.info.raw_f(line="qwen35v3", round_name=f"{P}{h}", model=START, step="pairs", max_cost=600)
        else:
            g.write_volume = reached("the merge's write (every guard passed)")
            g.v2th_merge.info.raw_f(prefix=P, line="qwen35v3")
    elif STEP in ("write", "tasks-off", "tasks-on", "resample-off", "resample-on", "grade-off"):
        from train import task_requests as t

        t.SHARED = Volume()
        t.read = read_volume
        t.upload = lambda *a, **k: None
        t.subject_tasks = reached("the request writer")
        t.comply_tasks = lambda out: []

        def sample_remote(items, out, model, ids, answers, thinking, sampling_name="", *a, **k):
            if sampling_name != "k20":
                raise SystemExit(f"sample_tasks would get sampling {sampling_name!r}")
            raise Reached(f"sample_tasks {out} model={model or 'base'} thinking={thinking} sampling={sampling_name} "
                          f"server={k.get('server') or 'production pool'}")

        t.sample_tasks = type("S", (), {"remote": staticmethod(sample_remote)})
        t.grade_tasks = type("G", (), {"remote": staticmethod(reached("grade_tasks"))})
        h = STEP.split("-")[-1] if "-" in STEP else "off"
        name = f"qwen35-v3-r{P[:-1]}{h}"
        steps = {"write": "write", "tasks-off": "comply,sample,grade", "tasks-on": "sample,grade",
                 "resample-off": "resample", "resample-on": "resample", "grade-off": "grade"}[STEP]
        if STEP == "write":
            t.task_requests.info.raw_f(name=name, step="write", formats=",".join(f"{f}=1" for f in t.FORMATS))
        else:
            if STEP.startswith("resample"):  # the round's first pairs (the resample reads them)
                FILES[f"qwen35/v3/data/{P}{h}/dpo.jsonl"] = []
            t.task_requests.info.raw_f(name=name, model=MODEL, step=steps)
    elif STEP == "pool":  # later rounds: the round's own safety pool (qwen35/round_start.sh)
        from train import safety_search as s

        s.pool = reached("the safety pool builder")
        s.upload = lambda *a, **k: None
        s.safety_search.info.raw_f(model=MODEL, run=f"qwen35-v3-{P}pool", model_name="qwen35-v3", out=f"qwen35/v3/data/{P}off",
                                   step="pool", recipe=2)
    elif STEP in ("safety-off", "safety-on"):
        from train import safety_search as s

        s.SHARED = Volume()
        s.read_volume = lambda path: [{"id": "h1"}]
        sampled = []

        def safety_measure(config, items, template):  # every run of the sample step (the model's, base's), then on
            m.check_sampling_name(config["name"], config.get("sampling") or m.SAMPLING)
            sampled.append(f"{config['name']} {config.get('sampling')} server={m.server_for(config)}")
            return ""

        def pairs_read(run, root):
            raise Reached(" | ".join(["measure " + x for x in sampled]) + " | then the pairs step's first read")

        class AfterSampling:  # the pairs step's first read (the runs' records) ends the walk of this step
            def read_file(self, path):
                pairs_read(None, None)

        s.measure = type("M", (), {"remote": staticmethod(safety_measure)})
        s.fetch_run = pairs_read
        s.SHARED = AfterSampling()
        h = STEP.split("-")[1]
        s.safety_search.info.raw_f(model=MODEL, run=f"qwen35-v3-{P}{h}-safety-{START}", model_name=f"qwen35-v3-{START}",
                                   out=f"qwen35/v3/data/{P}{h}", step="sample,pairs", recipe=2,
                                   base_run=BASE_RUN, thinking=h == "on", skip_base=h == "on")
    else:
        raise SystemExit(f"unknown step {STEP}")


try:
    main()
except Reached as r:
    print(f"REACHED {r}")
