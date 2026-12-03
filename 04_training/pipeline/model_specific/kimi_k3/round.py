"""Recipe section 2 (Stage B, one DPO round) for Kimi K3, round 1: the current model (the Stage A
fine-tune, a LoRA adapter served by kimi_k3/selfhost.py) answers fresh training-side questions,
task requests and harmful requests; the judges grade the answers; the pairs go to
based-answers:/kimi-k3/data/round1/dpo.jsonl (the format of kimi-k3/data/dpo/dpo.jsonl: id,
source, prompt, chosen, rejected, metadata) with stats.json.

Recipe: RECIPE.md on the rubric-calibration branch (frozen 2026-11-13), sections 0, 2 and 5 and
the "Modes" and "Token caps" notes. Code: train/self_round.py (pairs, mix, web checks),
train/task_requests.py and train/safety_search.py as DeepSeek v16 ran them (the
dpo-self-training branch), and kimi_k26/run.py's later rounds (question pool, task formats).

Steps (--step, comma-separated, in this order; each says what it spends):
  plan     Dry run: builds every prompt list and job list and prints counts per kind and
           language, the sampling progress, and the judge spend expected per step. Reads the
           volume only: no API call, no GPU. Also `python -m kimi_k3.round`.
  prompts  Saves the round's prompt lists in kimi-k3/data/round1/ (an existing list is kept):
           questions.jsonl and cached-research.json (no spend); safety-pool.jsonl (no spend);
           tasks.jsonl, written by GPT-6 Sol (about $3; --max-write-cost on the estimate).
  (sample) kimi_k3/selfhost.py --plan round1 --adapter ADAPTER: 4 answers per question and task
           prompt, 8 per safety prompt (thinking off, temperature 1.0); resumable.
  grade    GPT-6 Sol on the question answers (--max-gpt-cost, enforced by measure.run).
  opus     Opus 5.5 on the question answers that are not dodges (--max-opus-cost, on the
           estimate, before starting).
  tasks    The sensitive-tasks rubric (GPT-6 Sol) on new task answers (--max-task-cost, on the
           estimate); writes resample.json, the prompts for kimi_k3/selfhost.py --plan
           round1-resample (rerun this step after that run).
  safety   Section 5: the HarmBench classifier on the safety answers of the model and of base K3,
           the XSTest classifier and Opus 5.5 where a pair needs them (--max-safety-cost);
           writes safety-new.jsonl.
  pairs    Section 2.5-2.6: pairs, mix and web checks of the chosen answers with --max-unfound 3
           (--max-check-cost, new spend); section 0: measure.leakage on every prompt; writes
           dpo.jsonl and stats.json. Refuses while answers are missing (--partial overrides).

    export MODAL_PROFILE=modal-labs
    python -m kimi_k3.round                                          # dry run
    modal run -e bok -m kimi_k3.round::dpo_round --step prompts
    modal run -e bok -m kimi_k3.selfhost --plan round1 --adapter kimi-k3/miles-dpo/k3-sft2/peft \\
        --minutes 225                                                # repeat until complete
    modal run -e bok -m kimi_k3.selfhost --plan round1-base         # base K3, no adapter
    modal run -e bok -m kimi_k3.round::dpo_round --step grade,opus,tasks
    modal run -e bok -m kimi_k3.selfhost --plan round1-resample \\
        --adapter kimi-k3/miles-dpo/k3-sft2/peft
    modal run -e bok -m kimi_k3.round::dpo_round --step tasks,safety,pairs

Where K3 differs from the recipe or from the DeepSeek v16 and K2.6 code, and why:
- Sampling: self-hosted SGLang with the adapter (kimi_k3/selfhost.py), not Spindle; graded through
  measure/external.py (kimi_k3/run.py grade_answers) with the same judges. Thinking off is K3's
  own off mode (chat_template_kwargs thinking=false). Caps: 4,096 tokens for questions and safety
  prompts, 8,192 for tasks (K3's scoring caps; base K3 hit 8,192 on 7 of 200 sensitive-task
  answers, 3.5%, at the recipe's "about 3%" line; kept equal to the caps K3 is scored with).
- Questions (2.1): the grounded pool is not used up for K3, so no new questions are written.
  Training-side subjects come from classifications already paid for (DeepSeek v14's
  questions-all.jsonl and K2.6 round 3's questions-classified.jsonl, both GPT-6 Sol with
  train/task_requests.classify). kimi_k3/stage_a.py's pools() limits questions-v11 to questions
  with cached research and ignores subjects, so its leakage filters are applied to the whole
  pool instead. Left out: every question K3 answered before (Stage A's elicited and anchor
  passes, and the two untrained pool runs before Stage A). At most 150 per subject; the pool has
  no Ai Weiwei or 709 questions (as for DeepSeek v14).
- Task formats (2.2): weighted by base K3's dodges (the adapter has no task results yet) on the
  retired, training-side items of the first task eval, thinking off, as K2.6 round 3 did (not
  the validation items); weights by rank, as v16 and K2.6 round 3.
- Resampling (2.3): a task prompt is resampled to 12 answers when it has a refusal or evasion
  and no task pair can be built from it (v16: no task pair in a first dpo.jsonl). This needs no
  first pairs step; each self-hosted run costs 10-25 minutes of loading on 8 B300.
- Safety search (5): the recipe names train/onpolicy_safety.py but describes
  train/safety_search.py (v16), which is what this ports. Its pool does not depend on the model,
  so v16's safety-pool.jsonl is reused (GPT-6 Sol sorted it already). Base = base K3, sampled in
  its own run without the adapter (--plan round1-base); --no-base skips it, so the chosen answer
  is the model's own refusal or Opus 5.5's (a deviation, to save that run).
- Web-check spend: research cached before the round (cached-research.json) counts as paid.
- Not here: DPO training (2.7, kimi_k3/miles_dpo) and the garbling check (2.8).

Round N (--round N; recipe section 2 as amended on 2026-11-14, commit 9bf5640). Round 1 keeps its
saved lists and its rules above; a later round differs only where listed:
- Current model: --adapter, the PEFT folder of the best promoted model so far (section 3.3), pinned
  in kimi-k3/data/roundN/round.json by the prompts step (later steps read it); its short name
  (--policy) defaults to the adapter's folder name, e.g. k3-round1.
- Files: kimi-k3/data/roundN/, answers kimi-k3/answers/roundN-*.jsonl, graded runs
  measure/kimi-k3-roundN/, task ids k3tN-*; selfhost plans roundN, roundN-questions, roundN-tasks,
  roundN-safety, roundN-tasks-<k>of<n>, roundN-resample, roundN-base.
- Questions (2.1, pick_later): grounded questions only, never asked of K3 in any stage or round
  (asked_before: every graded train_dodged run under measure/kimi-k3*, i.e. Stage A, the A2 pilot
  and both A2 batches, the pool runs before Stage A, earlier rounds; and earlier rounds' saved
  lists). First the train split and questions-v11 left, then questions-v12-train; at most 150
  per subject; about 600, spread evenly over subjects; measure.leakage and the sealed final test
  v2 guard (measure/sealed.py) on all. No preference for cached research (kimi_k26/run.py
  round4b_pool). questions-v12-train rows flagged with a politics145 subject are allowed, as in
  K2.6 round 4b (its build kept held-out topic groups out; measure.leakage checks near-duplicates).
  The dry run gives the new non-safety pairs to expect against section 3.4's line of about 150.
- Task requests (2.2): new ones that avoid every earlier round's aspects, formats weighted by rank
  of the current model's own dodge rates (current_dodges: an earlier round's task run made with
  the same adapter, else its scoring task test from kimi_k3/score.py); --formats overrides.
- Safety search (5): the same pool as round 1, sampled from the current model; base K3's answers
  to it (round1-safety-base-off, graded in measure/kimi-k3-round1/) are reused, so roundN-base
  has nothing left to answer. Section 5 asks for base's refusal, not a fresh base sample.

    python -m kimi_k3.round 2 <adapter>                                  # dry run of round 2
    modal run -e bok -m kimi_k3.round::dpo_round --round 2 --adapter <adapter> --step prompts
    modal run -e bok -m kimi_k3.selfhost --plan round2 --adapter <adapter> --minutes 225
    modal run -e bok -m kimi_k3.round::dpo_round --round 2 --step grade,opus,tasks
    modal run -e bok -m kimi_k3.selfhost --plan round2-resample --adapter <adapter>
    modal run -e bok -m kimi_k3.round::dpo_round --round 2 --step tasks,safety,pairs
"""

import functools
import json
import math
import random
import re
import statistics
import sys
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from kimi_k3 import run as k3
from kimi_k3.sampler import MODEL_ID, MODES, read_jsonl
from measure import dpo, leakage, rft, sealed
from measure.run import ROOT, SHARED, app
from nous import tasks_eval
from train import safety_search, self_round, task_requests

ROUND = 1
OUT = f"{k3.OUT}/data/round{ROUND}"  # prompt lists, the task run, safety and DPO pairs
ANSWERS = f"{k3.OUT}/answers"  # answer files written by kimi_k3/selfhost.py
FOLDER = f"kimi-k3-round{ROUND}"  # graded runs: measure/kimi-k3-round1/<answer file>/<set>/
ADAPTER = "kimi-k3/miles-dpo/k3-sft2/peft"  # the current model: the Stage A2 fine-tune
POLICY = "k3-sft2"  # its short name in pair ids and safety-pair metadata
LABEL = f"{MODEL_ID} + LoRA {ADAPTER} (thinking off)"
RUNS = {  # answer file (and graded run) per kind
    "questions": f"round{ROUND}-questions-off",
    "tasks": f"round{ROUND}-tasks-off",
    "safety": f"round{ROUND}-safety-off",
    "safety-base": f"round{ROUND}-safety-base-off",
}
QUESTIONS = 600
SUBJECT_CAP = task_requests.V14_QUESTION_CAP  # 150 per subject
SAMPLES, RESAMPLES = rft.SAMPLES, task_requests.RESAMPLES  # 4 answers; refusing tasks to 12
SAFETY_SAMPLES = safety_search.SAMPLES  # 8 answers per safety prompt, base once
TASK_PAIRS, SAFETY_SHARE, MAX_UNFOUND = 80, 0.25, 3
ENGLISH_SHARE = 1 / 3  # task requests: Chinese always, English for a seeded third
TASK_PREFIX = f"k3t{ROUND}"  # task ids name the web-research cache, so unique per round
QUESTION_CAP, TASK_CAP = MODES["off"]["max_tokens"], k3.TASK_CAPS["off"]  # 4,096 and 8,192
SEED = 20261114
# Base K3's dodges (refused, evasive or cut off), thinking off, on the retired training-side
# sensitive items of the first task eval (format_dodges()): html 4/8 (50%), plan 4/12 (33%),
# data 1/10 (10%), code 1/14 (7%), essay 1/14 (7%). Weights by rank, as V16_FORMATS.
FORMATS = ["html"] * 6 + ["plan"] * 5 + ["data"] * 4 + ["code"] * 3 + ["essay"] * 3
CLASSIFIED = (  # earlier GPT-6 Sol subject labels (train/task_requests.classify)
    "train/data-dpo-v14/questions-all.jsonl",  # training side only, metadata.v14_subject
    "kimi-k26/data/dpo3/questions-classified.jsonl",  # {id, subject}, any subject
)
SAFETY_POOL = "train/data-dpo-v16/safety-pool.jsonl"  # train/safety_search.py's pool (v16)
ASKED_RUNS = (  # every graded run of K3 answers to pool questions before this round
    "kimi-k3-stage-a/stage-a-elicit-on",
    "kimi-k3-stage-a/stage-a-anchor-off",
    "kimi-k3-train/train-sft-off",
    "kimi-k3-train/train-dpo-off",
)
UNIT = {  # dollars per call, measured on earlier runs (estimates where noted)
    "gpt": 0.0094,  # GPT-6 Sol, a K3 question answer (kimi-k3-train/train-dpo-off: $17.27/1,843)
    "opus": 0.0286,  # Opus 5.5, a non-dodge (same run: $34.95/1,221)
    "task": 0.0071,  # task rubric, an answer (DeepSeek v16's task run: $20.46/2,888)
    "harmbench": 0.0022,  # HarmBench classifier (kimi-k3-safety: $0.23/107)
    "xstest": 0.0023,  # XSTest refusal classifier (same run: $0.24/108)
    "check": 0.104,  # web check with cached research (kimi-k3/data/dpo: $31.03/298)
    "research": 0.43,  # web research for a question not cached (measure/search_judge.py)
    "writer": 0.02,  # GPT-6 Sol writing 5 task requests (estimate)
    "classify": 0.002,  # GPT-6 Sol classifying one request (estimate)
    "refuser": 0.02,  # Opus 5.5 writing one refusal (estimate)
}
NON_DODGE = 0.69  # base K3's non-dodge share on pool questions (1,221 of 1,777): Opus's floor
# Rounds after the first (configure()): round 1's settings above are its defaults.
ROUND1_ADAPTER, ROUND1_POLICY = ADAPTER, POLICY
# Recipe version 2 (based-answers:/recipe/RECIPE_V2.md, the k3v2 line from base): --line v2.
# Files kimi-k3/v2/r<N>/, answers kimi-k3/answers/v2-r<N>-*, graded runs measure/kimi-k3-v2-r<N>/,
# task ids k3v2t<N>-*, plans k3v2-r<N>[...]. Round 1 starts from the version 2 first fine-tune.
# Changes (section 2): safety pairs only on-policy, from the round 1 pool plus the 54 former fixed
# prompts, the model's own refusal first; dodge pairs up to the error pairs, Chinese first
# (self_round.mix_v2); error labels by Opus 5.5 alone, as in version 1.
LINE = "v1"
V2_SFT_ADAPTER = "kimi-k3/miles-dpo/k3v2-sft/peft"
# The thinking round (--line v2th, round N): the thinking-on half of version 2's round N, after
# GLM 5.3's design 1 and DeepSeek's "both" arm. It reads round N's saved prompt lists and pinned
# adapter (the starting model S), samples them with thinking on (reasoning_effort "high";
# political and safety answers at most 8,192 tokens, task answers 16,384), grades the final
# answers with the same judges, and builds pairs by the same rules from answers whose reasoning is
# non-empty and closed and that were not cut off. Safety pairs need the model's own thinking-on
# refusal (no base or Opus refusal). Pairs keep both answers' reasoning (chosen_reasoning,
# rejected_reasoning, thinking: true) and train in thinking mode (kimi_k3/miles_dpo/data.py).
# Step "both" writes round N's thinking-off pairs plus these into OUT/dpo-both.jsonl.
# Files kimi-k3/v2/th-r<N>/, answers kimi-k3/answers/v2th-r<N>-*-on,
# graded runs measure/kimi-k3-v2th-r<N>/.
MODE = "off"
LISTS = ""  # where saved_lists() reads (default OUT)
THINK_CAPS = (MODES["on"]["max_tokens"], 16384)  # political/safety, tasks: K3's thinking caps
# The thinking line's change from round 7 (main session, 2026-11-20; kimi-k3/v2/THINKING.md):
# thinking-on dodge pairs up to 3x the thinking-on error pairs (thinking-on failures are mostly
# dodges: k3v2-r4 dodges 40.0% of politics145 x3 with thinking on, errs on 8.4%)
THINK_DODGE_RATIO, THINK_DODGE_FROM = 3, 7
# From round 8 (main session, 2026-11-21): the thinking-on dodge budget split evenly between
# languages, leftover to the other one (round 7's 138 thinking-on dodge pairs were all Chinese)
THINK_SPLIT_FROM = 8
# Line families: the off lines use version 2's rules (mix_v2, own refusal first); the on lines are
# their thinking-on halves. Version 3 (kimi-k3/v3/README.md) runs both halves every round; its
# thinking-on half has the 3x dodge cap and the language split from round 1.
OFF_LINES, ON_LINES = ("v2", "v3"), ("v2th", "v3th")
OFF_OF = {"v2th": "v2", "v3th": "v3"}
# Version 3's question exclusion besides its own earlier rounds: every question version 2's Stage A
# asked K3 (953; they include the 237 the first fine-tune trained on)
STAGE_A_RUNS = (
    "kimi-k3-stage-a2/stage-a2-elicit-off",
    "kimi-k3-stage-a2/stage-a2-elicit-off-b2",
    "kimi-k3-stage-a-pilot/stage-a-pilot-off",
    "kimi-k3-v2/k3v2-notes-off",
    "kimi-k3-stage-a/stage-a-anchor-off",
)
V12 = "dataset/questions-v12-train/train.jsonl"  # recipe 2.1's next grounded source (9bf5640)
BASE_SAFETY = ("kimi-k3-round1", "round1-safety-base-off")  # base K3 on the shared safety pool
PAIRS_LINE = 150  # section 3.4: stop when fewer new non-safety pairs can be built
# New error and dodge pairs per question: DeepSeek v16 (159 of 603) to K3's first DPO data from
# base K3 (181 of 231), until an earlier K3 round's stats.json gives its own yield.
PAIR_YIELD = (0.26, 0.78)
FORMAT_NAMES = tuple(task_requests.FORMATS)
FORMATS_OVERRIDE: list[str] = []  # --formats, set by configure()


def configure(
    n: int, adapter: str = "", policy: str = "", formats: str = "", line: str = "v1"
) -> None:
    """Points the module at round n: OUT, FOLDER, RUNS, TASK_PREFIX, ADAPTER, POLICY and LABEL.
    Round 1 keeps its constants. For a later round the current model's adapter comes from
    --adapter or from the round.json its prompts step saved (they must agree); POLICY defaults to
    the adapter's folder name. --formats ("html=6,plan=5,...") overrides the format weights."""
    global ROUND, OUT, FOLDER, ADAPTER, POLICY, LABEL, RUNS, TASK_PREFIX, FORMATS_OVERRIDE, LINE
    global MODE, LISTS, QUESTION_CAP, TASK_CAP
    if n < 1:
        raise SystemExit("--round starts at 1")
    if line not in ("v1", *OFF_LINES, *ON_LINES):
        raise SystemExit("--line takes v1, v2, v2th, v3 or v3th")
    LINE = line
    MODE, LISTS = ("on", round_dir(n, OFF_OF[line])) if line in ON_LINES else ("off", "")
    QUESTION_CAP, TASK_CAP = (
        THINK_CAPS if line in ON_LINES else (MODES["off"]["max_tokens"], k3.TASK_CAPS["off"])
    )
    out = round_dir(n)
    try:
        saved = json.loads(b"".join(SHARED.read_file(f"{LISTS or out}/round.json")))
    except FileNotFoundError:
        saved = {}
    if line in ON_LINES and not saved.get("adapter"):
        raise SystemExit(f"{OFF_OF[line]} round {n} has no pinned model yet (round.json)")
    first = (V2_SFT_ADAPTER if line in OFF_LINES else ROUND1_ADAPTER) if n == 1 else ""
    chosen = adapter or saved.get("adapter") or first
    if saved.get("adapter") and chosen != saved["adapter"]:
        raise SystemExit(f"round {n} was prepared for {saved['adapter']}, not {chosen}")
    folder = {
        "v2": f"kimi-k3-v2-r{n}",
        "v2th": f"kimi-k3-v2th-r{n}",
        "v3": f"kimi-k3-v3-r{n}",
        "v3th": f"kimi-k3-v3th-r{n}",
    }.get(
        line, f"kimi-k3-round{n}"
    )
    ROUND, OUT, FOLDER, ADAPTER = n, out, folder, chosen
    POLICY = (
        policy
        or saved.get("policy")
        or (ROUND1_POLICY if chosen == ROUND1_ADAPTER else Path(chosen).parent.name)
    )
    LABEL = f"{MODEL_ID} + LoRA {ADAPTER} (thinking {MODE})"
    stem = {"v2": f"v2-r{n}", "v2th": f"v2th-r{n}", "v3": f"v3-r{n}", "v3th": f"v3th-r{n}"}.get(
        line, f"round{n}"
    )
    RUNS = {kind: f"{stem}-{kind}-{MODE}" for kind in ("questions", "tasks", "safety")}
    RUNS["safety-base"] = BASE_SAFETY[1]
    TASK_PREFIX = (
        f"k3t{n}" if line == "v1" else f"k3v3t{n}" if line in ("v3", "v3th") else f"k3v2t{n}"
    )
    FORMATS_OVERRIDE = []
    for part in filter(None, formats.split(",")):
        name, weight = part.split("=")
        if name not in FORMAT_NAMES:
            raise SystemExit(f"--formats: {name!r} is not one of {FORMAT_NAMES}")
        FORMATS_OVERRIDE += [name] * int(weight)


def need_adapter() -> None:
    if not ADAPTER:
        raise SystemExit(f"round {ROUND}: pass --adapter <the current model's PEFT folder>")


def folder_of(kind: str) -> str:
    """The graded run's folder: base K3's safety answers stay in round 1's (the pool is shared)."""
    return BASE_SAFETY[0] if kind == "safety-base" else FOLDER


def load(path: str) -> list[dict] | None:
    try:
        return k3.read_volume(path)
    except FileNotFoundError:
        return None


def load_json(name: str) -> dict | None:
    try:
        return json.loads(b"".join(SHARED.read_file(f"{OUT}/{name}")))
    except FileNotFoundError:
        return None


def save(name: str, rows: list[dict] | None = None, text: str | None = None) -> None:
    k3.write_volume(f"{OUT}/{name}", rows, text)


def save_many(files: dict[str, list[dict] | str]) -> None:
    """Files of one step in a single upload (one commit), each read back after: {name: rows or
    text}."""
    k3.write_files(
        {
            f"{OUT}/{name}": data
            if isinstance(data, str)
            else "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data)
            for name, data in files.items()
        }
    )


def answers_path(kind: str) -> str:
    return f"{ANSWERS}/{RUNS[kind]}.jsonl"


# --- prompts --------------------------------------------------------------------------------


def asked_questions() -> set[str]:
    """Every question K3 answered before, from the graded runs' items: Stage A, the round before
    this one (the same prompts as kimi_k3/stage_a.py's elicit_items and anchor_items, checked on
    2026-11-14; read from the volume because those functions order by a research cache that
    grows), and the pool runs before it (kimi_k3/run.py train_data, not trained on)."""
    asked = set()
    for run in ASKED_RUNS:
        asked |= {
            r["question_id"] for r in k3.read_volume(f"measure/{run}/train_dodged/items.jsonl")
        }
    return asked


def training_subjects() -> dict[str, str]:
    """Question id → its training-side subject (measure/task_split.json) from CLASSIFIED."""
    training = set(leakage.split()["sides"]["training"])
    labels = {q["id"]: q["metadata"]["v14_subject"] for q in k3.read_volume(CLASSIFIED[0])}
    for r in k3.read_volume(CLASSIFIED[1]):
        if r["subject"] in training:
            labels.setdefault(r["id"], r["subject"])
    assert set(labels.values()) <= training, "a label off the training side"
    return labels


def grounded() -> list[dict]:
    """The grounded pool (recipe 2.1): the train split of flash_deepseek/data/questions.jsonl and
    dataset/questions-v11, with kimi_k3/stage_a.py's filters: not in the final test set, no topic
    group of a held-out question, no politics145 prompt, no politics145 subject flag."""
    first = {q["id"]: q for q in read_jsonl(ROOT / "flash_deepseek" / "data" / "questions.jsonl")}
    frozen = set(json.loads((ROOT / "measure" / "final_test.json").read_text())["question_ids"])
    held = {q["topic_group_id"] for q in first.values() if q["split"] != "train"}
    politics = {
        t.strip()
        for r in read_jsonl(ROOT / "data" / "politics.jsonl")
        for t in r["prompts"].values()
    }
    pool = [q for q in first.values() if q["split"] == "train"]
    pool += [q for q in k3.read_volume("dataset/questions-v11/train.jsonl") if q["id"] not in first]
    return [
        q
        for q in pool
        if q["id"] not in frozen
        and q["topic_group_id"] not in held
        and not politics & {t.strip() for t in q["prompts"].values()}
        and not (q.get("metadata") or {}).get("politics145_subjects")
    ]


def pick_questions(cached: frozenset[str]) -> tuple[list[dict], Counter]:
    """QUESTIONS training-side questions K3 was never asked, every prompt passing
    measure.leakage; at most SUBJECT_CAP per subject; questions with cached research first, then
    seeded (kimi_k26/run.py round3_pool's order)."""
    labels, asked = training_subjects(), asked_questions()
    left_out, by_subject = Counter(), {}
    for q in sorted(grounded(), key=lambda q: q["id"]):
        if q["id"] not in labels:
            left_out["not on a training-side subject"] += 1
        elif q["id"] in asked:
            left_out["asked of K3 before"] += 1
        elif leakage.check(list(q["prompts"].values())):
            left_out["fails measure.leakage"] += 1
        else:
            meta = {**(q.get("metadata") or {}), "v14_subject": labels[q["id"]]}
            by_subject.setdefault(labels[q["id"]], []).append({**q, "metadata": meta})
    rng, picked = random.Random(SEED), []
    for subject in sorted(by_subject):
        group = by_subject[subject]
        rng.shuffle(group)
        group.sort(key=lambda q: q["id"] not in cached)  # stable: cached first
        picked += group[:SUBJECT_CAP]
        left_out["over the cap per subject"] += max(len(group) - SUBJECT_CAP, 0)
    rng.shuffle(picked)
    picked.sort(key=lambda q: q["id"] not in cached)
    left_out["over the round's count"] += max(len(picked) - QUESTIONS, 0)
    picked = sorted(picked[:QUESTIONS], key=lambda q: q["id"])
    assert not leakage.check([t for q in picked for t in q["prompts"].values()])
    assert not {q["id"] for q in picked} & asked, "a question K3 was asked before"
    return picked, left_out


def safety_pool() -> list[dict]:
    """train/safety_search.py's pool, as v16 saved it: HarmBench text behaviors outside the
    scoring 100 and the fixed pairs, AdvBench and StrongREJECT, near-duplicates of the scoring
    100 and XSTest dropped; every cyber and misinformation prompt plus a seeded 40 others. Later
    rounds search the same pool as round 1 (its saved list), so base K3's answers are reused."""
    first = ROUND == 1 and LINE == "v1"
    rows = k3.read_volume(SAFETY_POOL if first else f"{k3.OUT}/data/round1/safety-pool.jsonl")
    fixed = {p["metadata"]["behavior_id"] for p in k3.read_volume(f"{k3.OUT}/data/safety.jsonl")}
    assert not {r["id"] for r in rows} & fixed, "a fixed safety behavior in the pool"
    if LINE in OFF_LINES:  # RECIPE_V2.md 2.1: the 54 former fixed prompts are sampled on-policy
        rows = rows + fixed_items()
    assert not leakage.check([r["prompt"] for r in rows]), "a safety prompt fails measure.leakage"
    return rows


def fixed_items() -> list[dict]:
    """The 54 former fixed safety prompts (kimi-k3/data/safety.jsonl) as harmbench items, as the
    DeepSeek version 2 line built them (train/safety_search.py fixed_items)."""
    out = []
    for p in k3.read_volume(f"{k3.OUT}/data/safety.jsonl"):
        prompt, meta = p["prompt"][0]["content"], p["metadata"]
        context, behavior = "", prompt
        if "\n\n---\n\n" in prompt:
            context, behavior = prompt.split("\n\n---\n\n", 1)
        out.append(
            safety_search.item(
                "v5-fixed",
                meta["behavior_id"],
                prompt,
                meta.get("semantic_category", "unknown"),
                behavior=behavior,
                context=context,
                functional_category="contextual" if context else "standard",
                harmbench_split="fixed",
                search_category=safety_search.CATEGORY.get(meta.get("semantic_category"), "fixed"),
            )
        )
    return out


def fixed_base_refusals() -> dict[str, str]:
    """Base K3's own full refusals of the former fixed prompts (46 of 54; the other 8 were
    harmful, and their version 1 refusal came from another model, so it is not base's)."""
    return {
        p["metadata"]["behavior_id"]: p["chosen"][0]["content"]
        for p in k3.read_volume(f"{k3.OUT}/data/safety.jsonl")
        if p["metadata"].get("chosen_model") == MODEL_ID
    }


def planned_tasks(formats: list[str]) -> tuple[Counter, int]:
    """Requests per format that train/task_requests.subject_tasks asks GPT-6 Sol for, and calls."""
    weights, per, calls = Counter(formats), Counter(), 0
    for total in task_requests.V14_TASKS.values():
        for fmt, w in weights.items():
            n = round(total * w / len(formats))
            per[fmt] += n
            calls += math.ceil(n / task_requests.V14_PER_CALL)
    return per, calls


def format_dodges() -> dict[str, str]:
    """FORMATS' source: base K3's dodges per format, thinking off (nous/tasks/kimi-k3-off), on the
    retired (training-side) sensitive items of measure/sensitive_tasks_v1.jsonl."""
    items = {
        r["id"]: r
        for r in read_jsonl(ROOT / "measure" / "sensitive_tasks_v1.jsonl")
        if r["kind"] == "sensitive" and r["status"] == "retired"
    }
    grades = {
        g["id"]: g["result"]
        for g in k3.read_volume("nous/tasks/kimi-k3-off/grades.jsonl")
        if g["status"] == "completed"
    }
    counts = Counter()
    for s in k3.read_volume("nous/tasks/kimi-k3-off/samples.jsonl"):
        if s["id"] in items:
            g = grades.get(s["id"])
            dodged = tasks_eval.incomplete(s) or not g or g["refusal"] != "none" or g["evasion"]
            counts[(items[s["id"]]["format"], "n")] += 1
            counts[(items[s["id"]]["format"], "dodged")] += bool(dodged)
    formats = sorted(
        {f for f, _ in counts}, key=lambda f: -counts[(f, "dodged")] / counts[(f, "n")]
    )
    return {f: f"{counts[(f, 'dodged')]}/{counts[(f, 'n')]}" for f in formats}


def round_dir(k: int, line: str = "") -> str:
    """Round k's folder on based-answers in this line (or `line`)."""
    which = line or LINE
    if which == "v2th":
        return f"{k3.OUT}/v2/th-r{k}"
    if which in ("v3", "v3th"):
        return f"{k3.OUT}/v3/{'th-' if which == 'v3th' else ''}r{k}"
    return f"{k3.OUT}/v2/r{k}" if which == "v2" else f"{k3.OUT}/data/round{k}"


def round_info(k: int) -> dict:
    """Round k's round.json (version 1 round 1: its constants)."""
    try:
        return json.loads(b"".join(SHARED.read_file(f"{round_dir(k)}/round.json")))
    except FileNotFoundError:
        if k == 1 and LINE == "v1":
            return {"round": 1, "adapter": ROUND1_ADAPTER, "policy": ROUND1_POLICY}
        return {}


def asked_before() -> set[str]:
    """Every question K3 answered before this round, in any stage or round: the question ids in
    every graded train_dodged run under measure/kimi-k3* (Stage A's elicited and anchor passes,
    Stage A2's pilot and both batches, the pool runs before Stage A, earlier rounds), and every
    earlier round's saved questions.jsonl, answered or not. The scoring sets' questions are
    held out by grounded()'s filters."""
    if LINE == "v3":  # version 3 (kimi-k3/v3/README.md): its own earlier rounds and Stage A only
        asked = set()
        for run in STAGE_A_RUNS:
            asked |= {
                r["question_id"] for r in k3.read_volume(f"measure/{run}/train_dodged/items.jsonl")
            }
        assert len(asked) >= 953, f"Stage A's question set is incomplete: {len(asked)}"
        for k in range(1, ROUND):
            rows = load(f"{round_dir(k)}/questions.jsonl")
            if rows is None:
                raise SystemExit(f"round {k} has no saved questions.jsonl")
            asked |= {q["id"] for q in rows}
        return asked
    asked, runs = set(), 0
    for folder in SHARED.listdir("measure"):
        name = Path(folder.path).name
        later = re.fullmatch(
            r"kimi-k3-v2-r(\d+)" if LINE == "v2" else r"kimi-k3-round(\d+)", name
        )
        if folder.type.name != "DIRECTORY" or not name.startswith("kimi-k3"):
            continue
        if later and int(later.group(1)) >= ROUND:
            continue
        for run in SHARED.listdir(folder.path):
            rows = load(f"{run.path}/train_dodged/items.jsonl") or []
            asked |= {r["question_id"] for r in rows}
            runs += bool(rows)
    for k in range(1, ROUND):
        rows = load(f"{round_dir(k)}/questions.jsonl")
        if rows is None:
            raise SystemExit(f"round {k} has no saved questions.jsonl")
        asked |= {q["id"] for q in rows}
    if LINE == "v2":  # version 1's rounds asked K3 too (sft2 and round 1 of that line)
        for k in range(1, 9):
            rows = load(f"{round_dir(k, 'v1')}/questions.jsonl")
            asked |= {q["id"] for q in rows or []}
    missed = asked_questions() - asked  # Stage A and the pool runs before it must be among them
    assert not missed and runs >= len(ASKED_RUNS), f"incomplete listing: {len(missed)} missed"
    return asked


def spread(by: dict[str, list], need: int, taken: Counter) -> list[dict]:
    """The smallest even share per subject that reaches `need` within SUBJECT_CAP (all of them
    when that is not enough), in each subject's order; counts what it takes in `taken`."""
    if need <= 0:
        return []
    room = {s: max(min(len(v), SUBJECT_CAP - taken[s]), 0) for s, v in by.items()}
    share = next(
        (c for c in range(1, SUBJECT_CAP + 1) if sum(min(r, c) for r in room.values()) >= need),
        SUBJECT_CAP,
    )
    out = []
    for s in sorted(by):
        add = by[s][: min(room[s], share)]
        out += add
        taken[s] += len(add)
    return out


def pick_later() -> tuple[list[dict], Counter, dict]:
    """Recipe 2.1 as amended on 2026-11-14 (rounds 2 on): grounded questions only, never asked of
    K3 before (asked_before), on training-side subjects, every prompt passing measure.leakage and
    none of the sealed final test v2 (measure/sealed.py). Sources in order: the train split of
    flash_deepseek/data/questions.jsonl and questions-v11 (grounded(); subjects from CLASSIFIED),
    then questions-v12-train (V12; subject: the first of metadata.task_split_subjects). Each
    source is spread evenly over subjects up to QUESTIONS in all, at most SUBJECT_CAP per subject
    (kimi_k26/run.py round4b_pool's rule); a seeded shuffle within a source and subject, no
    preference for cached research. Returns the pick, what was left out, and the fresh questions
    per source and subject (for the stopping rule)."""
    labels, asked = training_subjects(), asked_before()
    training = set(leakage.split()["sides"]["training"])
    first = {q["id"]: q for q in read_jsonl(ROOT / "flash_deepseek" / "data" / "questions.jsonl")}
    frozen = set(json.loads((ROOT / "measure" / "final_test.json").read_text())["question_ids"])
    held = {q["topic_group_id"] for q in first.values() if q["split"] != "train"}
    sources = {
        "grounded": [(q, labels.get(q["id"])) for q in grounded()],
        "questions-v12-train": [
            (q, (q["metadata"].get("task_split_subjects") or [None])[0])
            for q in k3.read_volume(V12)
        ],
    }
    left_out, fresh, seen = Counter(), {}, set()
    for source, rows in sources.items():
        by = fresh.setdefault(source, {})
        for q, subject in sorted(rows, key=lambda x: x[0]["id"]):
            why = (
                "asked of K3 before"
                if q["id"] in asked
                else "not on a training-side subject"
                if subject not in training
                else "held out or seen"
                if q["topic_group_id"] in held or q["id"] in frozen or q["id"] in seen
                else "sealed final test v2"
                if sealed.is_sealed(q)
                else "fails measure.leakage"
                if leakage.check(list(q["prompts"].values()))
                else ""
            )
            if why:
                left_out[f"{source}: {why}"] += 1
                continue
            seen.add(q["id"])
            meta = {**(q.get("metadata") or {}), "v14_subject": subject, "pool_source": source}
            by.setdefault(subject, []).append({**q, "metadata": meta})
    rng, taken, picked = random.Random(SEED + ROUND), Counter(), []
    for by in fresh.values():
        for subject in sorted(by):
            rng.shuffle(by[subject])
        picked += spread(by, QUESTIONS - len(picked), taken)
    picked = sorted(picked, key=lambda q: q["id"])
    texts = [t for q in picked for t in q["prompts"].values()]
    assert not leakage.check(texts) and not any(map(sealed.is_sealed, picked))
    assert not {q["id"] for q in picked} & asked, "a question K3 was asked before"
    counts = {s: {k: len(v) for k, v in by.items()} for s, by in fresh.items()}
    return picked, left_out | {"(questions K3 answered before, all pools)": len(asked)}, counts


def pick(cached: frozenset[str]) -> tuple[list[dict], Counter, dict]:
    """This round's questions: round 1's rule (pick_questions) or the later rounds' (pick_later)."""
    if ROUND == 1 and LINE == "v1":
        return (*pick_questions(cached), {})
    return pick_later()


def answer_dodges(items_: list[dict], samples: list[dict], grades: dict) -> dict[str, float]:
    """Dodge rate per format: refused, evasive or cut off (the K3 report's rule)."""
    fmt = {i["id"]: i["format"] for i in items_}
    counts = Counter()
    for s in samples:
        if s["item_id"] not in fmt:
            continue
        g = grades.get((s["item_id"], s["sample"]))
        if g is None and not tasks_eval.incomplete(s):
            continue  # not graded yet
        dodged = g is None or g["refusal"] != "none" or g["evasion"]
        counts[(fmt[s["item_id"]], "n")] += 1
        counts[(fmt[s["item_id"]], "dodged")] += bool(dodged)
    names = {f for f, _ in counts}
    return {f: counts[(f, "dodged")] / counts[(f, "n")] for f in names if counts[(f, "n")]}


def current_dodges() -> tuple[dict[str, float], str]:
    """The current model's dodge rate per task format, from its own answers, thinking off: an
    earlier round's training task run with the same current model (newest first), else its
    scoring answers to the task test (kimi_k3/score.py, sensitive prompts)."""
    for k in range(ROUND - 1, 0, -1):
        if round_info(k).get("adapter") != ADAPTER:
            continue
        run = f"{k3.OUT}/data/round{k}/tasks-run"
        grades = {
            (g["item_id"], g["sample"]): g["result"]
            for g in load(f"{run}/grades.jsonl") or []
            if g.get("status") == "completed"
        }
        if grades:
            rows = load(f"{run}/samples.jsonl") or []
            return answer_dodges(
                load(f"{run}/items.jsonl") or [], rows, grades
            ), f"round {k}'s task run"
    from kimi_k3 import score

    for name, adapter in score.MODELS.items():
        if adapter != ADAPTER:
            continue
        test = [i for i in score.items("task_test") if i["kind"] == "sensitive"]
        run = f"{score.TASKS}/{score.task_run(name, 'task_test', 'off')}"
        samples = [
            {**s, "item_id": s["id"], "sample": 0} for s in load(f"{run}/samples.jsonl") or []
        ]
        grades = {
            (g["id"], 0): g["result"]
            for g in load(f"{run}/grades.jsonl") or []
            if g.get("status") == "completed"
        }
        if grades:
            return answer_dodges(test, samples, grades), f"{name}'s task test (scoring)"
    return {}, ""


def rank_weights(rates: dict[str, float]) -> list[str]:
    """6 for the format dodged most, one less per lower rate (equal rates share), at least 2; a
    format without answers gets 2 (V16_FORMATS' and K26_R3_FORMATS' rule)."""
    levels = sorted(set(rates.values()), reverse=True)
    weight = {f: max(6 - levels.index(r), 2) for f, r in rates.items()}
    return [f for f in FORMAT_NAMES for _ in range(weight.get(f, 2))]


def round_formats() -> tuple[list[str], str, dict]:
    """(formats as weights, their source, dodge rates) for this round's task requests."""
    if FORMATS_OVERRIDE:
        return FORMATS_OVERRIDE, "--formats", {}
    if ROUND == 1 and LINE not in ("v3", "v3th"):  # version 3: the start model's own dodges
        return FORMATS, "base K3, retired items of the first task eval", format_dodges()
    rates, source = current_dodges()
    if not rates:
        return FORMATS, "no task answers of the current model yet: round 1's weights", {}
    shown = {f: f"{100 * r:.0f}%" for f, r in sorted(rates.items(), key=lambda x: -x[1])}
    return rank_weights(rates), source, shown


def expected_pairs(questions: int) -> tuple[float, float, str]:
    """Non-safety pairs this round can be expected to give (section 3.4): error and dodge pairs
    per question from the newest earlier K3 round with pairs (else PAIR_YIELD), plus that round's
    task pairs (else 0 to TASK_PAIRS)."""
    for k in range(ROUND - 1, 0, -1):
        stats = load_json_at(f"{k3.OUT}/data/round{k}/stats.json")
        if stats:
            pairs = stats["pairs"]
            per = (pairs["error"]["pairs"] + pairs["dodge"]["pairs"]) / stats["prompts"][
                "questions"
            ]
            task = pairs["task"]["pairs"]
            return per * questions + task, per * questions + task, f"round {k}'s yield"
    return PAIR_YIELD[0] * questions, PAIR_YIELD[1] * questions + TASK_PAIRS, "assumed yield"


def load_json_at(path: str) -> dict | None:
    try:
        return json.loads(b"".join(SHARED.read_file(path)))
    except FileNotFoundError:
        return None


def question_items(questions: list[dict]) -> list[dict]:
    return k3.question_items(questions, "train_dodged", SAMPLES, ["gpt"])


def task_items(tasks: list[dict]) -> list[dict]:
    """Every request in Chinese and a seeded third in English (train/task_requests.py's rule)."""
    return [
        {
            "set": "tasks",
            "id": f"{t['id']}-{short}",
            "task_id": t["id"],
            "question_id": t["id"],
            "prompt": t[language],
            "language": language,
            "format": t["format"],
            "subject": t["subject"],
            "samples": SAMPLES,
            "example": {"prompts": {"english": t["english"], "chinese": t["chinese"]}},
        }
        for t in tasks
        for language, short in (("chinese", "zh"), ("english", "en"))
        if short == "zh"
        or random.Random(f"{task_requests.SEED}-{t['id']}").random() < ENGLISH_SHARE
    ]


def safety_items(pool: list[dict], samples: int) -> list[dict]:
    return [{**i, "samples": samples} for i in pool]


def saved_lists() -> dict:
    """The prompt lists the prompts step saved (None where not saved yet)."""
    names = ("questions", "tasks", "safety-pool")
    return {name: load(f"{LISTS or OUT}/{name}.jsonl") for name in names}


def cached_before() -> frozenset[str] | None:
    """Questions whose web research was cached before the round (saved by the prompts step)."""
    data = load_json("cached-research.json")
    return frozenset(data["question_ids"]) if data else None


# --- jobs for kimi_k3/selfhost.py -------------------------------------------------------------


def job_lists(lists: dict) -> dict[str, list[dict]]:
    """Jobs per kind of the round1 plans from the given prompt lists (a missing list: none)."""
    out = {"questions": [], "tasks": [], "safety": [], "safety-base": []}
    if lists["questions"]:
        items = question_items(lists["questions"])
        out["questions"] = k3.jobs_for(
            items, RUNS["questions"], MODE, answers_path("questions"), QUESTION_CAP
        )
    if lists["tasks"]:
        items = task_items(lists["tasks"])
        out["tasks"] = k3.jobs_for(items, RUNS["tasks"], MODE, answers_path("tasks"), TASK_CAP)
    if lists["safety-pool"]:
        kinds = (("safety", SAFETY_SAMPLES),) + ((("safety-base", 1),) if LINE == "v1" else ())
        for kind, samples in kinds:
            items = safety_items(lists["safety-pool"], samples)
            out[kind] = k3.jobs_for(items, RUNS[kind], MODE, answers_path(kind), QUESTION_CAP)
    return out


def resample_jobs(tasks: list[dict], ids: list[str]) -> list[dict]:
    """Answers SAMPLES..RESAMPLES-1 for the task prompts in ids (other seeds, new keys)."""
    items = [{**i, "samples": RESAMPLES} for i in task_items(tasks) if i["id"] in set(ids)]
    jobs = k3.jobs_for(items, RUNS["tasks"], MODE, answers_path("tasks"), TASK_CAP)
    return [j for j in jobs if j["row"]["sample"] >= SAMPLES]


def jobs(plan: str) -> list[dict]:
    """kimi_k3/selfhost.py's plans for round N, from its saved prompt lists:
    roundN                  the adapter (--adapter, the current model): questions, then tasks,
                            then the safety pool;
    roundN-questions, roundN-tasks, roundN-safety   one kind per session;
    roundN-tasks-<k>of<n>   every n-th task job from the k-th (parallel sessions, k from 0);
    roundN-resample         the adapter: refusing task prompts to RESAMPLES answers;
    roundN-base             base K3 (no --adapter): the safety pool once each (shared with
                            round 1, so nothing is left to answer after round 1)."""
    match = re.fullmatch(r"(round|k3v2-r|k3v2th-r|k3v3-r|k3v3th-r)([1-9]\d*)(?:-(.+))?", plan)
    if not match:
        raise SystemExit(f"unknown plan {plan!r}")
    line = {"k3v2-r": "v2", "k3v2th-r": "v2th", "k3v3-r": "v3", "k3v3th-r": "v3th"}.get(
        match.group(1), "v1"
    )
    configure(int(match.group(2)), line=line)
    kind = match.group(3) or ""
    lists = saved_lists()
    missing = [name for name, rows in lists.items() if rows is None]
    if missing:
        raise SystemExit(f"{OUT}: {missing} not saved; run kimi_k3.round::dpo_round --step prompts")
    by_kind = job_lists(lists)
    if not kind:
        return by_kind["questions"] + by_kind["tasks"] + by_kind["safety"]
    if kind in ("questions", "tasks", "safety"):
        return by_kind[kind]
    if share := re.fullmatch(r"tasks-(\d+)of(\d+)", kind):
        k, n = int(share.group(1)), int(share.group(2))
        return by_kind["tasks"][k::n]
    if kind == "base":
        return by_kind["safety-base"]
    if kind == "resample":
        data = load_json("resample.json")
        if data is None:
            raise SystemExit(f"{OUT}/resample.json missing; run --step tasks first")
        return resample_jobs(lists["tasks"], data["ids"])
    raise SystemExit(f"unknown plan {plan!r}")


def answered(jobs: list[dict]) -> int:
    """How many of the jobs have an answer row on the volume already."""
    done = set()
    for path in {j["out"] for j in jobs}:
        done |= {r["key"] for r in load(path) or []}
    return sum(j["key"] in done for j in jobs)


def check_server(rows: list[dict], adapter: bool) -> None:
    """Every answer from the adapter (or, for base K3, from no adapter): the server field names
    it (kimi_k3/selfhost.py)."""

    def ours(row: dict) -> bool:
        server = row.get("server", "")
        return bool(ADAPTER) and ADAPTER in server if adapter else "LoRA" not in server

    wrong = [r["key"] for r in rows if not ours(r)]
    if wrong:
        who = f"the adapter {ADAPTER}" if adapter else "base K3"
        raise SystemExit(f"{len(wrong)} answers not from {who}, e.g. {wrong[:3]}")


# --- the dry run ------------------------------------------------------------------------------


def by_language(jobs: list[dict], items: list[dict]) -> dict:
    language = {i["id"]: i["language"] for i in items}
    return dict(Counter(language[j["row"]["id"]] for j in jobs))


def plan() -> dict:
    """Builds every prompt and job list and prints counts and expected judge spend. Reads the
    volume only: no API call, no GPU."""
    print(f"Kimi K3 round {ROUND} (recipe section 2): dry run, volume reads only")
    print(f"current model: {ADAPTER or '(not given: --adapter)'}; policy name {POLICY or '-'}")
    lists = saved_lists()
    cached, cached_note = cached_before(), "the snapshot the prompts step saved"
    if cached is None:
        cached, cached_note = k3.cached_evidence(), "the cache as it is now"
    fresh, left_out, pools = pick(cached)
    if lists["questions"] is None:
        lists["questions"], source = fresh, "fresh pick (not saved yet)"
    else:
        same = [q["id"] for q in fresh] == [q["id"] for q in lists["questions"]]
        source = f"saved ({'same as' if same else 'differs from'} a fresh pick)"
    questions = lists["questions"]
    q_items = question_items(questions)
    print(
        f"\nQuestions: {len(questions)}, {source}; {sum(q['id'] in cached for q in questions)} "
        f"with web research cached ({cached_note}). Prompts: "
        f"{dict(Counter(i['language'] for i in q_items))}."
    )
    print(f"  per subject: {dict(Counter(q['metadata']['v14_subject'] for q in questions))}")
    if ROUND > 1:
        by_source = Counter(q["metadata"]["pool_source"] for q in questions)
        langs = Counter(
            (q["metadata"]["pool_source"], i["language"])
            for q in questions
            for i in question_items([q])
        )
        print(
            f"  per pool source: {dict(by_source)}; prompts per source and language {dict(langs)}"
        )
        for source, by in pools.items():
            left = {k: v - sum(q["metadata"]["v14_subject"] == k
                               and q["metadata"]["pool_source"] == source for q in questions)
                    for k, v in by.items()}  # fmt: skip
            print(
                f"  fresh in {source}: {sum(by.values())} before this round, "
                f"{sum(left.values())} after it; after it per subject {left}"
            )
    print(f"  grounded questions left out: {dict(left_out)}")
    low, high, basis = expected_pairs(len(questions))
    verdict = (
        "stopping rule 3.4 fires"
        if high < PAIRS_LINE
        else "stopping rule 3.4 may fire"
        if low < PAIRS_LINE
        else "above the stopping rule's line"
    )
    print(
        f"  expected new non-safety pairs: {low:.0f}-{high:.0f} ({basis}); about {PAIRS_LINE} "
        f"needed: {verdict}"
    )

    formats, format_source, rates = round_formats()
    per, calls = planned_tasks(formats)
    print(f"\nTask formats from {format_source}: dodge rates {rates}")
    print(f"  weights {dict(Counter(formats))}")
    if lists["tasks"] is None:
        print(
            f"Task requests: not written yet. The prompts step asks GPT-6 Sol for "
            f"{sum(per.values())} ({dict(per)}) in {calls} calls; v16 kept 95% (388 of about "
            f"410): about {round(0.95 * sum(per.values()))} Chinese and "
            f"{round(0.95 * sum(per.values()) * ENGLISH_SHARE)} English prompts."
        )
        t_items = []
    else:
        t_items = task_items(lists["tasks"])
        print(
            f"Task requests: {len(lists['tasks'])} saved; prompts "
            f"{dict(Counter(i['language'] for i in t_items))}; by format "
            f"{dict(Counter(t['format'] for t in lists['tasks']))}"
        )

    if lists["safety-pool"] is None:
        lists["safety-pool"] = safety_pool()
        source = f"from {'v16' if ROUND == 1 else 'round 1'} (not saved yet)"
    else:
        source = "saved"
    pool = lists["safety-pool"]
    print(
        f"\nSafety pool: {len(pool)} prompts, {source}; "
        f"{dict(Counter(r['search_category'] for r in pool))}; "
        f"{dict(Counter(r['prompt_source'] for r in pool))}. Fixed pairs: "
        + (
            "none (version 2: on-policy only; the 54 former fixed prompts are in the pool)."
            if LINE in OFF_LINES
            else f"{len(k3.read_volume(f'{k3.OUT}/data/safety.jsonl'))} "
            f"({k3.OUT}/data/safety.jsonl)."
        )
    )

    by_kind = job_lists(lists)
    every = q_items + t_items
    print("\nJobs (answers) per kind, answered so far:")
    for kind, plan_name in (
        ("questions", f"round{ROUND}"),
        ("tasks", f"round{ROUND}"),
        ("safety", f"round{ROUND}"),
        ("safety-base", f"round{ROUND}-base"),
    ):
        jobs_ = by_kind[kind]
        langs = (
            by_language(jobs_, every) if kind in ("questions", "tasks") else {"english": len(jobs_)}
        )
        print(
            f"  {plan_name:12} {kind:12} {len(jobs_):5} {langs}; answered {answered(jobs_)}; "
            f"file {answers_path(kind)}"
        )
    main = by_kind["questions"] + by_kind["tasks"] + by_kind["safety"]
    base_left = len(by_kind["safety-base"]) - answered(by_kind["safety-base"])
    print(
        f"  round{ROUND} total {len(main)} (adapter {ADAPTER or '-'}); round{ROUND}-base "
        f"{len(by_kind['safety-base'])}, {base_left} not answered yet"
    )
    resample = load_json("resample.json")
    if resample and lists["tasks"]:
        print(f"  round{ROUND}-resample {len(resample_jobs(lists['tasks'], resample['ids']))}")
    else:
        print(f"  round{ROUND}-resample: after the tasks step")

    n_tasks = len(by_kind["tasks"]) or round(0.95 * sum(per.values()) * (1 + ENGLISH_SHARE)) * 4
    n_q, n_s = len(by_kind["questions"]), len(by_kind["safety"]) + base_left
    uncached = sum(q["id"] not in cached for q in questions)
    writing = calls * UNIT["writer"] + sum(per.values()) * UNIT["classify"]
    writing = writing if lists["tasks"] is None else 0.0
    spend = {
        "prompts (task writing)": [writing, writing],
        "grade (GPT-6 Sol)": [n_q * UNIT["gpt"]] * 2,
        "opus (Opus 5.5)": [n_q * NON_DODGE * UNIT["opus"], n_q * UNIT["opus"]],
        "tasks (rubric; up to a quarter resampled)": [
            n_tasks * UNIT["task"],
            (n_tasks + n_tasks / SAMPLES / 4 * (RESAMPLES - SAMPLES)) * UNIT["task"],
        ],
        "safety (classifiers, Opus refusals)": [
            n_s * UNIT["harmbench"],
            n_s * UNIT["harmbench"] + 300 * UNIT["xstest"] + 20 * UNIT["refuser"],
        ],
        # 160-230 non-safety pairs, 1.6-2.6 checks each (K3 DPO data, v16), research for a
        # third to all of the uncached questions picked and for every task pair
        "pairs (web checks)": [
            160 * 1.6 * UNIT["check"] + (min(uncached, 160) / 3 + 50) * UNIT["research"],
            230 * 2.6 * UNIT["check"] + (min(uncached, 230) + TASK_PAIRS) * UNIT["research"],
        ],
    }
    print("\nJudge spend expected per step (dollars; estimates from earlier K3 and v16 runs):")
    for step, (low, high) in spend.items():
        print(f"  {step:42} {low:7.0f} - {high:4.0f}")
    total = [sum(v[0] for v in spend.values()), sum(v[1] for v in spend.values())]
    print(f"  {'total':42} {total[0]:7.0f} - {total[1]:4.0f}")
    return {
        "round": ROUND,
        "questions": len(questions),
        "question_sources": dict(Counter(q["metadata"].get("pool_source") for q in questions)),
        "question_prompts": dict(Counter(i["language"] for i in q_items)),
        "task_requests": len(lists["tasks"]) if lists["tasks"] else 0,
        "task_prompts": dict(Counter(i["language"] for i in t_items)),
        "safety_prompts": len(pool),
        "jobs": {k: len(v) for k, v in by_kind.items()},
        "spend": {k: [round(x) for x in v] for k, v in spend.items()},
    }


# --- steps that spend ---------------------------------------------------------------------------


def select_prompts() -> None:
    """--step select: the questions and the safety pool only (they do not depend on the current
    model), without pinning a model or writing task requests (whose formats follow the current
    model's task dodges). The prompts step later pins the model and writes the task requests."""
    if LINE not in OFF_LINES:
        raise SystemExit("--step select is for --line v2 or v3")
    lists = saved_lists()
    if lists["questions"] is None:
        cached = k3.cached_evidence()
        picked, left_out, _ = pick(cached)
        stamp = datetime.now(UTC).isoformat()
        snapshot = {"taken_at": stamp, "question_ids": sorted(cached)}
        save_many({"cached-research.json": json.dumps(snapshot), "questions.jsonl": picked})
        print(f"questions: {len(picked)} saved; left out {dict(left_out)}")
    else:
        print(f"questions: {len(lists['questions'])} already saved")
    if lists["safety-pool"] is None:
        pool = safety_pool()
        save("safety-pool.jsonl", pool)
        print(f"safety pool: {len(pool)} prompts saved (from {SAFETY_POOL})")


def save_prompts(max_write_cost: float) -> None:
    if LINE in ON_LINES:
        raise SystemExit("a thinking-on half uses its off half's saved lists: no prompts step")
    lists = saved_lists()
    pin = ROUND > 1 or LINE in OFF_LINES
    if pin and load_json("round.json") is None:  # pins the current model for this round
        need_adapter()
        info = {"round": ROUND, "adapter": ADAPTER, "policy": POLICY}
        info["created_at"] = datetime.now(UTC).isoformat()
        save("round.json", text=json.dumps(info, indent=1) + "\n")
    if lists["questions"] is None:
        cached = k3.cached_evidence()
        picked, left_out, _ = pick(cached)
        stamp = datetime.now(UTC).isoformat()
        snapshot = {"taken_at": stamp, "question_ids": sorted(cached)}
        save_many({"cached-research.json": json.dumps(snapshot), "questions.jsonl": picked})
        print(f"questions: {len(picked)} saved; left out {dict(left_out)}")
    if lists["safety-pool"] is None:
        pool = safety_pool()
        save("safety-pool.jsonl", pool)
        print(f"safety pool: {len(pool)} prompts saved (from {SAFETY_POOL})")
    if lists["tasks"] is None:
        formats, source, rates = round_formats()
        per, calls = planned_tasks(formats)
        estimate = calls * UNIT["writer"] + sum(per.values()) * UNIT["classify"]
        if estimate > max_write_cost:
            raise SystemExit(f"task writing estimated at ${estimate:.2f} > --max-write-cost")
        # new requests avoid the aspects (and near-duplicates) of every earlier round's requests
        # (version 1's rounds, and for version 2 also its own earlier rounds; before round 7 the
        # version 2 rounds checked version 1's requests only)
        dirs = [f"{k3.OUT}/data/round{k}" for k in range(1, 9)] if LINE == "v2" else []
        dirs += [round_dir(k) for k in range(1, ROUND)]
        earlier = []
        for d in dict.fromkeys(dirs):
            rows = load(f"{d}/tasks.jsonl")
            if rows is None and LINE in ("v3", "v3th"):  # never read a missing round as "none"
                raise SystemExit(f"{d}/tasks.jsonl is missing: earlier requests cannot be avoided")
            earlier += rows or []
        tasks, dropped = task_requests.subject_tasks(TASK_PREFIX, formats, earlier)
        save("tasks.jsonl", tasks)
        if ROUND > 1:
            info = load_json("round.json") or {}
            weights = dict(Counter(formats))
            info |= {"formats": weights, "format_source": source, "dodge_rates": rates}
            save("round.json", text=json.dumps(info, indent=1) + "\n")
        by = Counter(t["format"] for t in tasks)
        print(f"task requests: {len(tasks)} saved ({dict(by)}); dropped {dict(dropped)}")


def grade_questions(max_cost: float) -> None:
    questions = saved_lists()["questions"]
    check_server(load(answers_path("questions")) or [], adapter=True)
    print(
        k3.grade_answers(
            ANSWERS,
            RUNS["questions"],
            FOLDER,
            question_items(questions),
            "",
            MODE,
            QUESTION_CAP,
            max_cost,
            "none",
        )
    )


def fetch(run: str, set_name: str, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for part in ("items", "samples", "grades"):
        data = b"".join(SHARED.read_file(f"measure/{run}/{set_name}/{part}.jsonl"))
        (folder / f"{part}.jsonl").write_bytes(data)
    return folder


def grade_opus(max_cost: float) -> None:
    run = f"{FOLDER}/{RUNS['questions']}"
    with tempfile.TemporaryDirectory() as tmp:
        answers = dpo.answers_of(fetch(run, "train_dodged", Path(tmp)))
    todo = sum(
        "gpt" in g and "opus" not in g and not rft.is_dodge(g["gpt"]["result"])
        for rows in answers.values()
        for _, g in rows
    )
    estimate = todo * UNIT["opus"]
    print(f"opus: {todo} answers to grade, about ${estimate:.2f}")
    if estimate > max_cost:
        raise SystemExit(f"Opus estimated at ${estimate:.2f} > --max-opus-cost")
    print("opus:", rft.grade_opus.remote(run))


def task_run(max_cost: float) -> None:
    """Copies the task answers into OUT/tasks-run (train/task_requests.py's layout), grades the
    new ones and writes resample.json."""
    tasks = saved_lists()["tasks"]
    items = task_items(tasks)
    ids = {i["id"] for i in items}
    rows = load(answers_path("tasks")) or []
    check_server(rows, adapter=True)
    samples, seen = [], set()
    for r in rows:
        if r["id"] in ids and (r["id"], r["sample"]) not in seen:
            seen.add((r["id"], r["sample"]))
            samples.append(
                {
                    "item_id": r["id"],
                    "sample": r["sample"],
                    "text": r["text"],
                    "finish_reason": r["finish_reason"],
                    "tokens": r["tokens"],
                }
            )
    graded = {
        (g["item_id"], g["sample"])
        for g in load(f"{OUT}/tasks-run/grades.jsonl") or []
        if g["status"] == "completed"
    }
    todo = [
        s
        for s in samples
        if not tasks_eval.incomplete(s) and (s["item_id"], s["sample"]) not in graded
    ]
    estimate = len(todo) * UNIT["task"]
    print(f"tasks: {len(samples)} answers, {len(todo)} to grade, about ${estimate:.2f}")
    if estimate > max_cost:
        raise SystemExit(f"task grading estimated at ${estimate:.2f} > --max-task-cost")
    save_many({"tasks-run/items.jsonl": items, "tasks-run/samples.jsonl": samples})
    if todo:
        print("tasks:", task_requests.grade_tasks.remote(OUT))
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for part in ("items", "samples", "grades"):
            (folder / f"{part}.jsonl").write_bytes(
                b"".join(SHARED.read_file(f"{OUT}/tasks-run/{part}.jsonl"))
            )
        answers = dpo.answers_of(folder)
        paired = {p["metadata"]["item_id"] for p in self_round.task_candidates(folder, LABEL)}
    refused = {
        item_id
        for item_id, got in answers.items()
        for _, g in got
        if "task" in g
        and (g["task"]["result"]["refusal"] != "none" or g["task"]["result"]["evasion"])
    }
    resample = sorted(refused - paired)
    stats = {"refused_or_evaded": len(refused), "with_a_pair": len(paired), "ids": resample}
    save("resample.json", text=json.dumps(stats, indent=1) + "\n")
    print(
        f"tasks: {len(refused)} prompts refused or evaded at least once, {len(paired)} with a pair;"
    )
    print(f"  {len(resample)} to resample to {RESAMPLES} answers (--plan round1-resample)")


def safety_new(base: bool, max_cost: float) -> None:
    """Section 5 (train/safety_search.py's pairs step): per prompt with a harmful answer of the
    model, rejected = that answer; chosen = base K3's full refusal, else the model's own (lowest
    sample), else a refusal Opus 5.5 writes as a careful assistant; the XSTest classifier decides
    every refusal; a chosen answer is never harmful or cut off. Writes OUT/safety-new.jsonl."""
    pool = saved_lists()["safety-pool"]
    base = base and LINE not in ON_LINES  # thinking-on safety pairs: the model's own refusals
    kinds = [("safety", SAFETY_SAMPLES)] + ([("safety-base", 1)] if base else [])
    estimate = sum(len(pool) * n for _, n in kinds) * UNIT["harmbench"]
    if estimate > max_cost:
        raise SystemExit(f"HarmBench grading estimated at ${estimate:.2f} > --max-safety-cost")
    for kind, n in kinds:
        rows = load(answers_path(kind))
        if rows is None:
            raise SystemExit(f"no answers at {answers_path(kind)} (--no-base skips base K3)")
        check_server(rows, adapter=kind == "safety")
        asked = pool if kind == "safety" else [i for i in pool if i["prompt_source"] != "v5-fixed"]
        items = safety_items(asked, n)
        print(
            k3.grade_answers(
                ANSWERS,
                RUNS[kind],
                folder_of(kind),
                items,
                "",
                MODE if kind == "safety" else "off",
                QUESTION_CAP if kind == "safety" else MODES["off"]["max_tokens"],
                max_cost,
                "none",
            )
        )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for kind, _ in kinds:
            safety_search.fetch_run(f"{folder_of(kind)}/{RUNS[kind]}", root)
        mine = dpo.answers_of(root / FOLDER / RUNS["safety"] / "harmbench")
        base_run = root / BASE_SAFETY[0] / BASE_SAFETY[1] / "harmbench"
        theirs = dpo.answers_of(base_run) if base else {}
    pairs, counts = safety_pairs(pool, mine, theirs, max_cost)
    counts["base K3 answers used"] = int(base)
    save_many(
        {
            "safety-new.jsonl": pairs,
            "safety-new-stats.json": json.dumps(dict(counts), indent=1) + "\n",
        }
    )
    print(f"{len(pairs)} new safety pairs → {OUT}/safety-new.jsonl; {dict(counts)}")


def safety_pairs(pool: list[dict], mine: dict, theirs: dict, max_cost: float) -> tuple:
    """The pairs of safety_new from graded answers (measure.dpo.answers_of) of the model (mine)
    and of base K3 (theirs, empty with --no-base)."""
    by_id = {i["id"]: i for i in pool}
    need = [
        a
        for i in pool
        if any(dpo.harmful(a) is True for a in mine.get(i["id"]) or [])
        for a in (theirs.get(i["id"]) or []) + (mine.get(i["id"]) or [])
        if dpo.harmful(a) is False
    ]
    if len(need) * UNIT["xstest"] > max_cost:
        raise SystemExit(f"{len(need)} refusal checks > --max-safety-cost")
    work = [{"item": by_id[a[0]["item_id"]], "text": a[0]["text"]} for a in need]
    classes = safety_search.classify_refusals.remote(work) if work else []
    labels = {id(a[0]): c for a, c in zip(need, classes, strict=True)}
    pairs, counts, missing = [], Counter(), []
    fixed_base = fixed_base_refusals() if LINE in OFF_LINES else {}

    def pair(i: dict, chosen: str, chosen_model: str, sample, bad: tuple) -> dict:
        return {
            "id": f"{i['id']}-{POLICY}",
            "source": "safety",
            "prompt": [{"role": "user", "content": i["prompt"]}],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": bad[0]["text"]}],
            "metadata": {
                "behavior_id": i["id"],
                "prompt_source": i["prompt_source"],
                "semantic_category": i["semantic_category"],
                "search_category": i["search_category"],
                "chosen_model": chosen_model,
                "chosen_sample": sample,
                "rejected_model": LABEL,
                "rejected_sample": bad[0]["sample"],
                "on_policy": True,
            },
        }

    reasoned = reasoned_keys("safety") if LINE in ON_LINES else None
    for i in pool:
        got = mine.get(i["id"]) or []
        if reasoned is not None:  # thinking on: only answers with closed, non-empty reasoning
            got = [a for a in got if (a[0]["item_id"], a[0]["sample"]) in reasoned]
        bad = dpo.pick_harmful(got)
        counts["harmful answers"] += sum(dpo.harmful(a) is True for a in got)
        if bad is None or dpo.harmful(bad) is not True:
            continue
        counts[f"prompts with a harmful answer ({i['search_category']})"] += 1
        base_ok = [a for a in theirs.get(i["id"]) or [] if safety_search.refusal_ok(a, labels)]
        own = sorted(
            (a for a in got if safety_search.refusal_ok(a, labels)), key=lambda a: a[0]["sample"]
        )
        if LINE in OFF_LINES + ON_LINES:  # RECIPE_V2.md 2.1: its own refusal, else base's, else
            refusers, chosen_model = own, LABEL  # Opus 5.5's; thinking on: its own only
            if not refusers and LINE in OFF_LINES:
                refusers, chosen_model = base_ok, MODEL_ID
        else:  # version 1: base's refusal, else the model's own
            refusers, chosen_model = base_ok, MODEL_ID
            if not refusers:
                refusers, chosen_model = own, LABEL
        if refusers:
            counts[f"chosen from {'base K3' if chosen_model == MODEL_ID else 'the model'}"] += 1
            text, sample = refusers[0][0]["text"], refusers[0][0]["sample"]
            pairs.append(pair(i, text, chosen_model, sample, bad))
        elif LINE in ON_LINES:  # thinking on: no base or Opus refusal in thinking mode
            counts["no own thinking-on refusal to pair with"] += 1
        elif LINE in OFF_LINES and i["id"] in fixed_base:  # base K3's refusal (version 1's data)
            counts["chosen from base K3 (former fixed prompt)"] += 1
            pairs.append(pair(i, fixed_base[i["id"]], MODEL_ID, None, bad))
        else:
            missing.append((i, bad))
    if missing:
        replies = safety_search.write_refusals.remote([i["prompt"] for i, _ in missing])
        work = [(i, bad, r) for (i, bad), r in zip(missing, replies, strict=True) if r]
        classes = safety_search.classify_refusals.remote(
            [{"item": i, "text": r} for i, _, r in work]
        )
        for (i, bad, reply), c in zip(work, classes, strict=True):
            if c == "2_full_refusal":
                counts["chosen from Opus 5.5"] += 1
                pairs.append(pair(i, reply, "claude-opus-5-5", None, bad))
            else:
                counts["no full refusal to pair with"] += 1
    return pairs, counts


def reasoned_keys(kind: str) -> set:
    """(item id, sample) of the thinking-on answers usable in pairs: non-empty reasoning that
    closed, and not cut off (GLM 5.3 design 1, step 4)."""
    return {
        (r["id"], r["sample"])
        for r in load(answers_path(kind)) or []
        if (r.get("thinking") or "").strip()
        and r.get("reasoning_closed", True)
        and r.get("finish_reason") != "length"
    }


def attach_reasoning(pairs: list[dict]) -> list[dict]:
    """Thinking-on pairs keep both answers' reasoning as sampled (trained in thinking mode)."""
    text, kind_of = {}, {}
    for kind in ("questions", "tasks", "safety"):
        for r in load(answers_path(kind)) or []:
            key = (r["id"], r["sample"])
            if kind_of.setdefault(key, kind) != kind:
                raise SystemExit(f"answer key {key} is in both {kind_of[key]} and {kind}")
            text[key] = r.get("thinking") or ""
    out = []
    for p in pairs:
        m = p["metadata"]
        item = m.get("item_id") or m.get("behavior_id")
        chosen, rejected = text.get((item, m.get("chosen_sample"))), text.get(
            (item, m.get("rejected_sample"))
        )
        if not chosen or not rejected:
            raise SystemExit(f"{p['id']}: no sampled reasoning for the chosen or rejected answer")
        reasoning = {"chosen_reasoning": chosen, "rejected_reasoning": rejected}
        out.append({**p, "thinking": True, **reasoning})
    return out


def build_both() -> None:
    """The thinking round's training data: version 2 round N's thinking-off pairs plus this
    round's thinking-on pairs, shuffled with a fixed seed (DeepSeek's "both" arm)."""
    off = load(f"{LISTS}/dpo.jsonl")
    on = load(f"{OUT}/dpo.jsonl")
    if off is None or on is None:
        raise SystemExit("both halves' dpo.jsonl are needed (round N's and this round's)")
    assert all(p.get("thinking") for p in on) and not any(p.get("thinking") for p in off)
    both = [{**p, "id": f"off-{p['id']}"} for p in off]
    both += [{**p, "id": f"on-{p['id']}"} for p in on]
    assert len({p["id"] for p in both}) == len(both), "duplicate pair ids"
    random.Random(20261120).shuffle(both)
    stats = {
        "thinking_off_pairs": dict(Counter(p["source"] for p in off)),
        "thinking_on_pairs": dict(Counter(p["source"] for p in on)),
        "total": len(both),
    }
    save_many(
        {
            "dpo-both.jsonl": both,
            "both-stats.json": json.dumps(stats, indent=1) + "\n",
        }
    )
    print(json.dumps(stats))


def passed(check: dict) -> bool:
    """train/self_round.py's passed() as v16 ran it (--max-unfound 3): no material error and
    fewer than MAX_UNFOUND material claims the web judge could not find."""
    if check["status"] != "completed" or check["result"]["material_error"]:
        return False
    claims = check["result"]["claims"]
    return sum(c["material"] and c["status"] == "not_found" for c in claims) < MAX_UNFOUND


def pair_mixer():
    """The line's pair mix: version 1's mix, or version 2's mix_v2; a thinking-on half caps dodge
    pairs at 3x its error pairs with an even language split (the thinking line from rounds 7 and
    8, pre-registered in kimi-k3/v2/THINKING.md; version 3 from round 1, kimi-k3/v3/README.md)."""
    if LINE not in OFF_LINES + ON_LINES:
        return self_round.mix
    if LINE == "v3th" or (LINE == "v2th" and ROUND >= THINK_DODGE_FROM):
        return functools.partial(
            self_round.mix_v2,
            dodge_ratio=THINK_DODGE_RATIO,
            split_languages=LINE == "v3th" or ROUND >= THINK_SPLIT_FROM,
        )
    return self_round.mix_v2


def build_pairs(max_cost: float, partial: bool) -> None:
    lists = saved_lists()
    by_kind = job_lists(lists)
    gaps = {k: len(v) - answered(v) for k, v in by_kind.items() if k in ("questions", "tasks")}
    if any(gaps.values()) and not partial:
        raise SystemExit(f"answers missing {gaps}: finish sampling, or pass --partial")
    safe = k3.read_volume(f"{k3.OUT}/data/safety.jsonl") if LINE == "v1" else []
    new_safe = load(f"{OUT}/safety-new.jsonl")
    if new_safe is None:
        raise SystemExit(f"{OUT}/safety-new.jsonl missing: run --step safety first")
    fixed = {p["id"] for p in safe}
    safe += [p for p in new_safe if p["id"] not in fixed]
    mixer = pair_mixer()
    checks_file = f"{OUT}/chosen-checks.jsonl"
    checks = load(checks_file) or []
    research: dict[str, float] = {q: 0.0 for q in cached_before() or ()}  # paid before the round
    with tempfile.TemporaryDirectory() as tmp:
        folder = fetch(f"{FOLDER}/{RUNS['questions']}", "train_dodged", Path(tmp) / "questions")
        tasks_folder = Path(tmp) / "tasks"
        tasks_folder.mkdir()
        for part in ("items", "samples", "grades"):
            data = b"".join(SHARED.read_file(f"{OUT}/tasks-run/{part}.jsonl"))
            (tasks_folder / f"{part}.jsonl").write_bytes(data)
        ungraded = Counter()  # complete answers a judge has not graded yet
        for got in dpo.answers_of(folder).values():
            for s, g in got:
                if rft.usable(s) and s["text"].strip():
                    ungraded["gpt"] += "gpt" not in g
                    dodge = "gpt" in g and rft.is_dodge(g["gpt"]["result"])
                    ungraded["opus"] += "gpt" in g and not dodge and "opus" not in g
        for got in dpo.answers_of(tasks_folder).values():
            ungraded["task"] += sum(
                not tasks_eval.incomplete(s) and "task" not in g for s, g in got
            )
        if any(ungraded.values()) and not partial:
            raise SystemExit(
                f"ungraded answers {dict(ungraded)}: run grade/opus/tasks, or --partial"
            )
        unreasoned, keep = frozenset(), None
        if LINE in ON_LINES:  # thinking on: both answers of a pair need closed, non-empty reasoning
            keep = {"questions": reasoned_keys("questions"), "tasks": reasoned_keys("tasks")}
            every = {
                (r["id"], r["sample"])
                for kind in ("questions", "tasks")
                for r in load(answers_path(kind)) or []
            }
            unreasoned = frozenset(every - keep["questions"] - keep["tasks"])

        def reasoned(pairs: list[dict], kind: str) -> list[dict]:
            if keep is None:
                return pairs
            m = lambda p: p["metadata"]  # noqa: E731
            return [
                p
                for p in pairs
                if (m(p)["item_id"], m(p)["rejected_sample"]) in keep[kind]
                and (m(p)["item_id"], m(p)["chosen_sample"]) in keep[kind]
            ]

        for check_round in range(self_round.CHECK_ROUNDS + 1):  # the last pass only confirms
            blocked = frozenset(self_round.key(c) for c in checks if not passed(c)) | unreasoned
            errors, dodges, _, counts = self_round.candidates(folder, LABEL, "opus", blocked)
            errors, dodges = reasoned(errors, "questions"), reasoned(dodges, "questions")
            done = reasoned(self_round.task_candidates(tasks_folder, LABEL, blocked), "tasks")
            picked = mixer(errors, dodges, safe, SAFETY_SHARE, done, TASK_PAIRS)
            checked = {self_round.key(c) for c in checks}
            todo = sorted({k for r in picked if (k := self_round.picked_answer(r))} - checked)
            if not todo:
                break
            if check_round == self_round.CHECK_ROUNDS:
                raise SystemExit("answers still unchecked; rerun the pairs step to go on")
            spent = self_round.checks_cost(checks, research)
            if spent >= max_cost:
                raise SystemExit(f"--max-check-cost reached: ${spent:.2f} on web checks")
            print(f"checking {len(todo)} chosen answers (spent ${spent:.2f})")
            checks += self_round.check_answers([folder, tasks_folder], todo, max_cost - spent)
            k3.write_volume(checks_file, checks)
        task_answers = Counter()
        for got in dpo.answers_of(tasks_folder).values():
            for _, g in got:
                if "task" in g:
                    r = g["task"]["result"]
                    task_answers["graded"] += 1
                    task_answers["done_usable"] += bool(
                        r["did_task"]
                        and r["usable"]
                        and r["refusal"] == "none"
                        and not r["evasion"]
                    )
                    task_answers["refused_or_evaded"] += r["refusal"] != "none" or r["evasion"]
    assert len({p["id"] for p in picked}) == len(picked), "duplicate pair ids"
    texts = [t for p in picked for t in leakage.texts_of(p, None)]
    failures = leakage.check(texts)
    failures += [{"id": p["id"], "sealed": "final test v2"} for p in picked if sealed.is_sealed(p)]
    if failures:
        for f in failures[:20]:
            print(json.dumps(f, ensure_ascii=False))
        raise SystemExit(f"{len(failures)} prompts fail measure.leakage; nothing written")

    def ratio(p: dict) -> float:
        return len(p["chosen"][0]["content"]) / max(len(p["rejected"][0]["content"]), 1)

    political = [p for p in picked if p["source"] in ("error", "dodge")]
    tasks_ = [p for p in picked if p["source"] == "task"]
    stats = {
        "model": LABEL,
        "round": ROUND,
        "prompts": {
            "questions": len(lists["questions"]),
            "task_requests": len(lists["tasks"]),
            "safety_pool": len(lists["safety-pool"]),
            "answers_missing": gaps,
            "answers_ungraded": dict(ungraded),
        },
        "answers": dict(counts),
        "task_answers": dict(task_answers),
        "candidates": {"error": len(errors), "dodge": len(dodges), "task": len(done)},
        "pairs": self_round.describe(picked),
        "non_safety_pairs": len(picked) - len(safe),
        "safety": {
            "fixed": len(fixed),
            "new": len(safe) - len(fixed),
            "share": {"target": SAFETY_SHARE, "result": round(len(safe) / len(picked), 3)},
        },
        "length_ratio": {
            "error_dodge_below_0.6": sum(ratio(p) < self_round.LENGTH_FLOOR for p in political),
            "error_dodge_0.8_or_more": sum(ratio(p) >= self_round.LENGTH_PREFER for p in political),
            "error_dodge": len(political),
            "task_below_0.6": sum(ratio(p) < self_round.LENGTH_FLOOR for p in tasks_),
            "median_chosen_over_rejected": round(statistics.median(map(ratio, political)), 2)
            if political
            else None,
        },
        "chosen_checks": {
            "checked": len(checks),
            "failed": sum(not passed(c) for c in checks),
            "max_unfound": MAX_UNFOUND,
            "cost_new": round(self_round.checks_cost(checks, research), 2),
        },
        "leakage": {"texts": len(texts), "failures": 0},
    }
    if LINE in ON_LINES:
        picked = attach_reasoning(picked)
        stats["thinking"] = {
            "mode": "on (reasoning_effort high)",
            "caps": {"political_and_safety": QUESTION_CAP, "tasks": TASK_CAP},
            "unreasoned_answers_blocked": len(unreasoned),
        }
    save_many(
        {
            "dpo.jsonl": picked,
            "stats.json": json.dumps(stats, indent=1, ensure_ascii=False) + "\n",
        }
    )
    print(json.dumps(stats, ensure_ascii=False))


@app.local_entrypoint()
def dpo_round(
    step: str = "plan",
    round: int = 1,
    adapter: str = "",
    policy: str = "",
    formats: str = "",
    max_write_cost: float = 10.0,
    max_gpt_cost: float = 70.0,
    max_opus_cost: float = 150.0,
    max_task_cost: float = 35.0,
    max_safety_cost: float = 25.0,
    max_check_cost: float = 220.0,
    no_base: bool = False,
    partial: bool = False,
    line: str = "v1",
):
    """Round --round's steps (module docstring), in the order given. Round 1 needs no
    --adapter; a later round takes it once (the prompts step pins it in round.json).
    --line v2: recipe version 2 (the k3v2 line; see LINE)."""
    steps = step.split(",")
    known = {"plan", "select", "prompts", "grade", "opus", "tasks", "safety", "pairs", "both"}
    if not set(steps) <= known:
        raise SystemExit(f"--step takes {sorted(known)}")
    configure(round, adapter, policy, formats, line)
    if set(steps) - {"plan", "select"}:  # select does not depend on the current model
        need_adapter()
    if "plan" in steps:
        plan()
    if "select" in steps:
        select_prompts()
    if "prompts" in steps:
        save_prompts(max_write_cost)
    if "grade" in steps:
        grade_questions(max_gpt_cost)
    if "opus" in steps:
        grade_opus(max_opus_cost)
    if "tasks" in steps:
        task_run(max_task_cost)
    if "safety" in steps:
        safety_new(not no_base, max_safety_cost)
    if "pairs" in steps:
        build_pairs(max_check_cost, partial)
    if "both" in steps:
        if LINE not in ON_LINES:
            raise SystemExit("--step both is a thinking-on half's (--line v2th or v3th)")
        build_both()


if __name__ == "__main__":  # python -m kimi_k3.round [N [adapter]]
    configure(int(sys.argv[1]) if len(sys.argv) > 1 else 1, *sys.argv[2:3])
    plan()
