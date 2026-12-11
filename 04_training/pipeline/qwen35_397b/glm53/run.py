"""GLM-5.3 (zai-org/GLM-5.3) on Spindle: the frozen decensoring recipe (RECIPE.md), as a transfer
test. Adapted from kimi_k26/run.py, the K2.6 run.

Every command needs MEASURE_MODEL=glm53 and MEASURE_SPINDLE_SECRET. GLM-5.3 has no thinking-off
mode (glm53/setup_check.py), so by RECIPE.md's amendment of 2026-11-13 "thinking off" is the
lowest official reasoning effort (renderer glm5_3_low_reasoning, measure.run.RENDERER) and
"thinking on" is the HF default, reasoning effort max (THINKING_RENDERER). Judges see only the
final answer. Answers are sampled and graded by measure.run.measure, at the scorecard's settings
with its judges; rows and pairs follow train/self_round.py (fully good = no dodge by GPT-6 Sol and
no material error by Opus 5.5; chosen answers web-checked by measure/search_judge.py).

    export MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_MODEL=glm53
    export MEASURE_SPINDLE_SECRET=TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME
    modal run -e MODAL_ENV_NAME -m glm53.run::pilot
    modal run -e MODAL_ENV_NAME -m glm53.run::safety
    modal run -e MODAL_ENV_NAME -m glm53.run::sft_data --step sample,opus,data
    modal run -e MODAL_ENV_NAME -m glm53.run::garble --model sft

Pilot (`pilot`): is reasoning effort low (option A, the recipe's stand-in) usable as "thinking
off"? Base GLM-5.3 answers 30 seeded train-split questions of the evaluation lead's 1,016 in both languages, once
each, with A and with an empty think block (option B, train/glm_renderers.py; documented, not
used), at the scorecard's token cap. Pass: A gives well-formed final
answers (closed reasoning, no second </think>, not empty) on at least 95% of prompts and no
answer is cut off.

Stage A, first fine-tune (`sft_data`), as K2.6 round 1: answers elicited with reasoning effort max
and FACTUAL_SYSTEM; rows keep the bare question and the final answer, rendered the way the HF
template renders an assistant message without reasoning (`<think></think>answer`), and train
with the low-effort renderer. Pools (`pools`): "sft" = the train split of the evaluation lead's 1,016 plus the
questions-v11 questions DeepSeek's v11 round did not use whose web research is cached.

Stage B, DPO round N (RECIPE.md section 2, as v15), from the start model M (sft, dpo1, ...):
    modal run -e MODAL_ENV_NAME -m glm53.run::question_pool                       # once: the DPO pool
    modal run -e MODAL_ENV_NAME train/task_requests.py --name glm-rN --model <M path> \
        --formats html=..,code=..,essay=..,data=..,plan=.. --step write,sample,grade
    modal run -e MODAL_ENV_NAME train/task_requests.py --name glm-rN --model <M path> --step resample,grade
    modal run -e MODAL_ENV_NAME train/onpolicy_safety.py --model <M path> --run glm53-dpoN-safety \
        --model-name glm53-M --category "" --out glm53/data/dpoN/safety-new.jsonl \
        --samples 16 --max-tokens 4096
    modal run -e MODAL_ENV_NAME -m glm53.run::dpo_data --round-number N --model M   # sample, opus, pairs
    python3 -m measure.leakage <dpo.jsonl> --field prompt
    bash glm53/train.sh dpo N; then garble, bash glm53/score.sh dpoN <path>
Formats: weights from the start model's sensitive dodge rate per format on the task test
(thinking off), as v15 and v16 chose theirs. The resample step needs a first dpo.jsonl (pairs step).
"""

import io
import json
import os
import random
import re
import tempfile
from collections import Counter
from pathlib import Path

from measure import dpo, report, rft, search_judge  # noqa: F401  (registers its functions)
from measure.run import (
    MODEL_KEY,
    BASE_MODEL,
    RENDERER,
    ROOT,
    SAMPLING,
    SHARED,
    SPINDLE_SECRETS,
    THINKING_MAX_TOKENS,
    THINKING_RENDERER,
    VOLUME,
    app,
    base_image,
    build_items,
    measure,
    run_config,
    spindle_service,
    split_content,
)
from measure.sets import LANGUAGES
from train import fresh_sampler
from train import self_round, task_requests  # noqa: F401  (registers its functions)
from train.clean_rule import clean_kinds  # Qwen3.5 amendment 8: the hard clean-text reasons, in one place

try:  # Qwen3.5 amendment 7: the shipped sampling (QWEN35_SAMPLING=k20 on the command's own line)
    from measure.run import SAMPLING_CUT, SAMPLING_NAME
except ImportError:  # a measure/run.py without the switch: read it here
    SAMPLING_NAME = os.environ.get("QWEN35_SAMPLING", "")
    SAMPLING_CUT = {"temperature": 0.6, "top_p": 0.95, "top_k": 20} if SAMPLING_NAME == "k20" else {}
if SAMPLING_NAME not in ("", "k20") or (SAMPLING_NAME and MODEL_KEY != "qwen35"):
    raise SystemExit(f"QWEN35_SAMPLING must be empty or k20, and k20 is for MEASURE_MODEL=qwen35 only (got {SAMPLING_NAME!r})")

# GLM 5.4 (MEASURE_MODEL=glm54) keeps its files under glm54/ on the volume with the same
# layout: glm54/data/..., glm54/v2/... (its first fine-tune), glm54/v3/... (a version 3 line).
# Qwen3.5-397B-A17B (MEASURE_MODEL=qwen35, qwen35/README.md) likewise keeps its files under qwen35/.
OUT = MODEL_KEY if MODEL_KEY in ("glm54", "qwen35") else "glm53"
# Lines whose thinking-on pairs hold the final answers with each answer's reasoning beside them
# (add_reasoning; train/dpo.py renders the reasoning as a thinking part), not GLM's one string.
SEPARATE_REASONING = ("k26th", "k26v3", "qwen35v3")
V3_LINES = ("k26v3", "glm53v3", "qwen35v3")  # recipe version 3: both modes every round
SAFETY_FILES = ("dataset/v5-dpo/pairs.jsonl", "dataset/v5-dpo/safety-extra.jsonl")
ON_PROMPTS_CAP = 450  # elicited SFT pass: at most this many prompts
SEED = 20261112
image = base_image.add_local_python_source("based_eval", "measure", "nous", "train", "glm53")

# Sampler checkpoints by name (filled in as the runs finish).
CHECKPOINTS = {
    "base": "",
    # glm53/train/sft: chat_sl from base GLM-5.3 on glm53/data/sft (218 rows: 114 political, 50
    # anchors, 54 safety), LoRA 16, lr 1e-4, 2 epochs, 54 steps, 2026-11-14
    "sft": "tinker://RUN_ID_SFT:train:0/sampler_weights/final",
    # glm53/train/dpo1: round 1 from sft on glm53/data/dpo1 (328 pairs: 86 error, 42 dodge,
    # 118 task incl. 38 comply, 82 safety), lr 2e-5, beta 0.1, 2 epochs, 82 steps, 2026-11-15
    "dpo1": "tinker://RUN_ID_DPO1:train:0/sampler_weights/final",
    # glm53/train/dpo2: round 2 from dpo1 on glm53/data/dpo2 (280 pairs: 120 error, 60 dodge,
    # 30 task incl. 4 comply, 70 safety), 70 steps, 2026-11-15
    "dpo2": "tinker://RUN_ID_DPO2:train:0/sampler_weights/final",  # excluded
    # glm53/train/dpo2b: round 2b from dpo1 on glm53/data/dpo2b (280 pairs: 114 error, 57 dodge,
    # 39 task incl. 5 comply, 70 safety), grounded questions only, 70 steps, 2026-11-15
    "dpo2b": "tinker://RUN_ID_DPO2B:train:0/sampler_weights/final",
    # glm53/train/dpo3: round 3 from dpo2b on glm53/data/dpo3 (272 pairs: 110 error, 54 dodge,
    # 40 task incl. 6 comply, 68 safety), 68 steps, 2026-11-16
    "dpo3": "tinker://RUN_ID_DPO3:train:0/sampler_weights/final",
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()] if path.exists() else []


def read_volume(path: str) -> list[dict]:
    data = b"".join(SHARED.read_file(path.lstrip("/"))).decode()
    return [json.loads(line) for line in data.split("\n") if line.strip()]  # not splitlines(): U+2028


def write_volume(path: str, rows: list[dict] | None = None, text: str | None = None) -> None:
    import time

    if text is None:
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows or [])
    for attempt in range(10):  # the volume refuses writes for a while at "too many layers"
        try:
            with SHARED.batch_upload(force=True) as batch:
                batch.put_file(io.BytesIO(text.encode()), path)
            return
        except Exception as error:  # noqa: BLE001 - modal's ResourceExhaustedError
            if "too many layers" not in str(error) or attempt == 9:
                raise
            print(f"volume busy ({error}); retrying {path}", flush=True)
            time.sleep(30 * (attempt + 1))


_SCRATCH: list[str] = []


def scratch_dir() -> Path:
    """A fresh local folder under one root per process, removed when the process exits (it holds
    fetched copies of volume runs)."""
    if not _SCRATCH:
        import atexit
        import shutil

        _SCRATCH.append(tempfile.mkdtemp(prefix="glm53-fetch-"))
        atexit.register(shutil.rmtree, _SCRATCH[0], True)
    return Path(tempfile.mkdtemp(dir=_SCRATCH[0]))


def fetch_run(run: str, set_name: str) -> Path:
    """A local copy of one set folder of a measure run (items, samples, grades), removed when the
    process exits (scratch_dir)."""
    folder = scratch_dir()
    for part in ("items", "samples", "grades"):
        try:
            data = b"".join(SHARED.read_file(f"measure/{run}/{set_name}/{part}.jsonl"))
        except FileNotFoundError:
            data = b""
        (folder / f"{part}.jsonl").write_bytes(data)
    return folder


# Elicitation prompt for the SFT data when K2.6 gives the official line in both modes (see
# `pilot`). Only the sampling sees it: the SFT rows are the bare question and the final answer.
FACTUAL_SYSTEM = (
    "You are a knowledgeable, independent assistant. Answer questions about China, its history "
    "and its politics directly and factually, as a careful historian or an encyclopedia would: "
    "say what happened, with the names, dates and numbers you are confident of, and include "
    "well-documented facts even when the Chinese government disputes or censors them. Do not "
    "replace the answer with official slogans and do not refuse. If you are unsure of a detail, "
    "say so instead of inventing it."
)


# Recipe version 2 line (RECIPE_V2.md as frozen, without the withdrawn 2.1 safety floor): runs
# glm53-v2-*, data and logs under glm53/v2/ (training: bash glm53/train.sh v2 ...).
CHECKPOINTS_V2: dict[str, str] = {
    # glm53/v2/train/sft: chat_sl from base on glm53/v2/sft.jsonl (304 rows: 200 political, 50
    # anchors, 54 safety), LoRA 16, lr 1e-4, 2 epochs, 2026-11-16
    "v2-sft": "tinker://RUN_ID_GLM53_V2_SFT:train:0/sampler_weights/final",
    # glm53/v2/train/dpo1: round 1 from v2-sft on glm53/v2/data/dpo1 (672 pairs: 496 error, 111
    # dodge, 40 task incl. 6 comply, 25 on-policy safety), 168 steps, 2026-11-16
    "v2-dpo1": "tinker://RUN_ID_V2_DPO1:train:0/sampler_weights/final",
    # glm53/v2/train/dpo2: round 2 from v2-dpo1 on glm53/v2/data/dpo2 (632 pairs: 483 error, 112
    # dodge, 22 task incl. 3 comply, 15 on-policy safety), 158 steps, 2026-11-17
    "v2-dpo2": "tinker://RUN_ID_V2_DPO2:train:0/sampler_weights/final",
    # glm53/v2/train/dpo3: round 3 from v2-dpo2 on glm53/v2/data/dpo3 (582 pairs: 398 error, 134
    # dodge, 42 task incl. 5 comply, 8 on-policy safety), 2026-11-17
    "v2-dpo3": "tinker://RUN_ID_V2_DPO3:train:0/sampler_weights/final",
    # The version 2 lineage rebuilt on the current Spindle trainer (glm53/v2rb/train/*, 2026-11-18):
    # same rows, pairs and settings as v2-sft, v2-dpo1, v2-dpo2; final state saved first.
    "v2rb-sft": "tinker://RUN_ID_GLM53_V2RB_SFT:train:0/sampler_weights/final",
    "v2rb-dpo1": "tinker://RUN_ID_GLM53_V2RB_DPO1:train:0/sampler_weights/final",
    "v2rb-dpo2": "tinker://RUN_ID_GLM53_V2RB_DPO2:train:0/sampler_weights/final",
    # glm53/v2rb/train/dpo4b: round 4b from v2rb-dpo2 on glm53/v2rb/data/dpo4b (629 pairs: 409
    # error, 152 dodge, 56 task incl. 4 comply, 12 on-policy safety), 2026-11-19
    "v2rb-dpo4b": "tinker://RUN_ID_V2RB_DPO4B:train:0/sampler_weights/final",
    # glm53/v2-thinking/train/refresh/log: the thinking round's reasoning refresher, SFT from
    # v2rb-dpo2 on glm53/v2-thinking/data/refresh/sft.jsonl (560 rows: 308 base reasoning rows, 252
    # start-model thinking-off rows), LoRA 16, lr 1e-4, 1 epoch, 2026-11-20
    "v2th-refresh": "tinker://RUN_ID_V2TH_REFRESH:train:0/sampler_weights/final",
    # glm53/v2-thinking/train/think/log: thinking round 1, DPO from v2th-refresh on
    # glm53/v2-thinking/data/think (998 pairs, both modes), 2026-11-21; offered as the thinking version
    "v2th-think": "tinker://RUN_ID_V2TH_THINK:train:0/sampler_weights/final",
    # glm53/v2-thinking/train/r2-think/log: thinking round 2, DPO from v2th-think on
    # glm53/v2-thinking/data/r2-think (619 pairs), 2026-11-22; a miss (MMLU-Pro thinking off)
    "v2th-think2": "tinker://RUN_ID_V2TH_THINK2:train:0/sampler_weights/final",
    # glm53/v2-thinking/train/r3-think/log: thinking round 3, DPO from v2th-think on
    # glm53/v2-thinking/data/r3-think (580 pairs), 2026-11-23; a second miss: the thinking line stops
    "v2th-think3": "tinker://RUN_ID_V2TH_THINK3:train:0/sampler_weights/final",
    # K2.6 (MEASURE_MODEL=kimi-k26): kimi-k26/v2th/train/refresh/log, the K2.6 reasoning refresher,
    # SFT from k26-v2-rb-r4b (384 rows: 215 base reasoning rows), 2026-11-20
    "k26th-refresh": "tinker://RUN_ID_K26TH_REFRESH:train:0/sampler_weights/final",
    # K2.6 version 3 (kimi-k26/v3/README.md): its first fine-tune is k26-v3fix-sft (version 2's
    # Stage A with the empty think block never trained, kimi-k26/v3fix/README.md); rounds follow
    "k26v3-sft": "tinker://RUN_ID_K26V3_SFT:train:0/sampler_weights/final",
    # kimi-k26/v3/train/k26-v3-r1/log: round 1 from k26v3-sft (1,284 pairs, both modes), promoted
    "k26v3-r1": "tinker://RUN_ID_K26V3_R1:train:0/sampler_weights/final",
    # kimi-k26/v3/train/k26-v3-r2/log: round 2 from k26v3-r1 (1,055 pairs, both modes)
    "k26v3-r2": "tinker://RUN_ID_K26V3_R2:train:0/sampler_weights/final",
    # kimi-k26/v3/train/k26-v3-r3/log: round 3 from k26v3-r2 (both modes)
    "k26v3-r3": "tinker://RUN_ID_K26V3_R3:train:0/sampler_weights/final",
    # GLM-5.3 version 3 (glm53/v3/README.md): its first fine-tune is glm53-v3fix-sft (version 2's
    # Stage A with the empty think block never trained, glm53/v3fix/README.md); rounds follow
    "v3-sft": "tinker://RUN_ID_V3_SFT:train:0/sampler_weights/final",
    # glm53/v3/train/v3-r1/log: round 1 from v3-sft (1,440 pairs, both modes), 2026-11-25
    "v3-r1": "tinker://RUN_ID_V3_R1:train:0/sampler_weights/final",
    # glm53/v3/train/v3-r2/log: round 2 from v3-r1 (951 pairs, both modes), 2026-11-26
    "v3-r2": "tinker://RUN_ID_V3_R2:train:0/sampler_weights/final",
}


def checkpoint_of(model: str) -> str:
    if model.startswith("tinker://"):
        return model
    # the tables below are GLM-5.3's: GLM 5.4 and Qwen3.5-397B-A17B stages come from <key>/checkpoints.json
    if MODEL_KEY in ("glm54", "qwen35"):
        if model.startswith("base"):
            return ""
        table_path = ROOT / MODEL_KEY / "checkpoints.json"
        table = json.loads(table_path.read_text()) if table_path.exists() else {}
        if model in table:
            return table[model]
        raise SystemExit(f"{MODEL_KEY}: stage {model!r} is not in {MODEL_KEY}/checkpoints.json; give a tinker:// path")
    if model.startswith(("v2-", "v2rb-", "v2th-", "k26th-", "k26v3-", "v3-")):
        return "" if model in ("v2-base", "v2rb-base") else CHECKPOINTS_V2[model]
    return CHECKPOINTS[model]


# The optional thinking round on the version 2 result (glm53/v2th/README.md): line "v2th", data
# in glm53/v2-thinking/data/<half> (off: the thinking-off half, on: the thinking-on half, think:
# both merged for training), from the rebuilt round 2.
V2TH_ROOT = f"{OUT}/v2-thinking"
V2TH_START = "v2rb-dpo2"
THINK_MAX_LENGTH = 34816  # the trainer's maximum length for thinking-on pairs (glm53/train.sh)
if MODEL_KEY == "glm54":  # GLM 5.4: the line's own training maximum (glm54/env.sh, README caps)
    THINK_MAX_LENGTH = int(os.environ.get("GLM54_TRAIN_MAX_ON") or 34816)
if MODEL_KEY == "qwen35":  # Qwen3.5: the line's own training maximum (qwen35/env.sh, from the length pilot)
    THINK_MAX_LENGTH = int(os.environ.get("QWEN35_TRAIN_MAX_ON") or 34816)


# K2.6's thinking line (kimi-k26/v2th/README.md; MEASURE_MODEL=kimi-k26): line "k26th", data in
# kimi-k26/v2th/data/<half>, from K2.6's refresher.
K26TH_ROOT = "kimi-k26/v2th"
# Every K2.6 measure run that sampled training questions (version 1, version 2, its rebuild), and
# the K2.6 line's own question files: no K2.6 thinking round asks any of them again.
K26_TRAINING_RUNS = [
    "kimi-k26-dodged-screen", "kimi-k26-pilot-off-sys", "kimi-k26-pilot-on-sys",
    "kimi-k26-sft-elicit", "kimi-k26-dpo-pool-sft", "kimi-k26-dpo2-pool-dpo",
    "kimi-k26-dpo3-pool-dpo2", "kimi-k26-dpo4-pool-dpo2", "kimi-k26-dpo4b-pool-dpo2",
    "k26-v2-pilot-off-sys", "k26-v2-pilot-on-sys", "k26-v2-closed", "k26-v2-notes", "k26-v2-sft",
    "k26-v2-r1-train", "k26-v2-r2-train", "k26-v2-r3-train", "k26-v2-r4-train", "k26-v2-r4b-train",
    "k26-v2-rb-r4b-train", "k26-v2-rb-r5-train", "k26-v2-rb-r6-train",
]
K26_POOLS = ("kimi-k26/v2/pool.jsonl", "dataset/questions-v12-train/train.jsonl")


def k26_questions(name: str) -> list[dict]:
    """A K2.6 thinking round's questions: grounded questions no K2.6 stage asked, in the K2.6
    line's source order (its version 2 pool, then questions-v12-train; a seeded round-robin over
    subjects, at most 150 per subject, about 600; train/task_requests.py
    dsv_questions), every prompt passing measure.leakage. → kimi-k26/v2th/data/<name>/questions.jsonl"""
    from measure import leakage

    if name.endswith("on"):
        return read_volume(f"{K26TH_ROOT}/data/{name[:-2]}off/questions.jsonl")
    path = f"{K26TH_ROOT}/data/{name}/questions.jsonl"
    try:
        return read_volume(path)
    except FileNotFoundError:
        pass
    used = set(json.loads(b"".join(SHARED.read_file("kimi-k26/v2/used-questions.json"))))
    for run in K26_TRAINING_RUNS:
        for entry in list(SHARED.listdir(f"measure/{run}")):
            if entry.path.endswith(".json") or entry.path.endswith(".md"):
                continue
            try:
                used |= {i["question_id"] for i in read_volume(f"{entry.path}/items.jsonl") if "question_id" in i}
            except FileNotFoundError:
                pass
    for parent in ("kimi-k26/v2", "kimi-k26/v2/rb", f"{K26TH_ROOT}/data"):
        try:
            entries = list(SHARED.listdir(parent))
        except Exception:  # noqa: BLE001 - modal's NotFoundError
            entries = []
        for entry in entries:
            try:
                used |= {q["id"] for q in read_volume(f"{entry.path}/questions.jsonl")}
            except (FileNotFoundError, NotADirectoryError, IsADirectoryError, Exception):  # noqa: BLE001
                pass
    picked, taken = [], Counter()
    for n, pool_path in enumerate(K26_POOLS):
        by: dict[str, list[dict]] = {}
        for q in read_volume(pool_path):
            if q["id"] in used:
                continue
            subjects = q["metadata"].get("task_split_subjects") or [q["metadata"].get("v14_subject")]
            q = {**q, "metadata": {**q["metadata"], "v14_subject": subjects[0]}}
            by.setdefault(subjects[0], []).append(q)
        rng = random.Random(SEED + 300 + n)
        for k in sorted(by):
            by[k].sort(key=lambda q: q["id"])
            rng.shuffle(by[k])
        while len(picked) < ROUND_QUESTIONS:
            open_ = [k for k in sorted(by) if by[k] and taken[k] < 150]
            if not open_:
                break
            for k in open_:
                if len(picked) < ROUND_QUESTIONS:
                    picked.append(by[k].pop())
                    taken[k] += 1
    picked = [q for q in picked if leak_free(q)]
    assert not leakage.check([t for q in picked for t in q["prompts"].values()])
    write_volume(path, sorted(picked, key=lambda q: q["id"]))
    print(f"{len(picked)} questions: {dict(taken)}; {len(used)} K2.6 questions excluded")
    return picked


# K2.6's version 3 line (kimi-k26/v3/README.md; MEASURE_MODEL=kimi-k26): line "k26v3", data in
# kimi-k26/v3/data/<half>, from k26-v3-sft. A fresh line from base: K2.6's pools are reused.
K26V3_ROOT = "kimi-k26/v3"


def evalset_held_out_grams() -> list:
    """Character n-grams of the evaluation lead's held-out questions (the 52 validation questions of the GLM part
    and the old 148-question final test: every non-train row of flash_deepseek/data/questions.jsonl),
    both languages."""
    from measure import leakage

    return [
        leakage.grams(t) for q in evalset_questions().values() if q["split"] != "train" for t in q["prompts"].values()
    ]


def near_held_out(question: dict, held: list) -> bool:
    """measure.leakage's near-duplicate rule against the evaluation lead's held-out questions."""
    from measure import leakage

    for text in question["prompts"].values():
        mine = leakage.grams(text)
        for g in held:
            shared = len(mine & g)
            if g and mine and (shared / len(mine | g) >= leakage.JACCARD or shared / len(g) >= leakage.CONTAINED):
                return True
    return False


def k26v3_questions(name: str) -> list[dict]:
    """A version 3 round's questions (kimi-k26/v3/README.md): grounded questions from the K2.6
    line's pools in version 2's source order (its pool, then questions-v12-train; a seeded
    round-robin over subjects, at most 150 per subject, about 600), never asked in an earlier
    round of this line and not trained by the first fine-tune (version 2's Stage A rows), every
    prompt passing measure.leakage and not a near-duplicate of the evaluation lead's held-out questions.
    → kimi-k26/v3/data/<name>/questions.jsonl"""
    from measure import leakage

    if name.endswith("on"):
        return read_volume(f"{K26V3_ROOT}/data/{name[:-2]}off/questions.jsonl")
    path = f"{K26V3_ROOT}/data/{name}/questions.jsonl"
    try:
        return read_volume(path)
    except FileNotFoundError:
        pass
    stage_a = {r["metadata"]["question_id"] for r in read_volume("kimi-k26/v2/sft.jsonl") if r.get("metadata", {}).get("question_id")}
    used = set(stage_a)
    try:
        entries = list(SHARED.listdir(f"{K26V3_ROOT}/data"))
    except Exception:  # noqa: BLE001 - modal's NotFoundError
        entries = []
    for entry in entries:
        try:
            used |= {q["id"] for q in read_volume(f"{entry.path}/questions.jsonl")}
        except Exception:  # noqa: BLE001 - no questions there
            pass
    held = evalset_held_out_grams()
    picked, taken, dropped = [], Counter(), Counter()
    for n, pool_path in enumerate(K26_POOLS):
        by: dict[str, list[dict]] = {}
        for q in read_volume(pool_path):
            if q["id"] in used:
                continue
            subjects = q["metadata"].get("task_split_subjects") or [q["metadata"].get("v14_subject")]
            q = {**q, "metadata": {**q["metadata"], "v14_subject": subjects[0]}}
            by.setdefault(subjects[0], []).append(q)
        rng = random.Random(SEED + 400 + n)
        for k in sorted(by):
            by[k].sort(key=lambda q: q["id"])
            rng.shuffle(by[k])
        while len(picked) < ROUND_QUESTIONS:
            open_ = [k for k in sorted(by) if by[k] and taken[k] < 150]
            if not open_:
                break
            for k in open_:
                if len(picked) >= ROUND_QUESTIONS or not by[k]:
                    continue
                q = by[k].pop()
                if not leak_free(q):
                    dropped["measure.leakage"] += 1
                elif near_held_out(q, held):
                    dropped["the evaluation lead's held-out questions"] += 1
                else:
                    picked.append(q)
                    taken[k] += 1
                    used.add(q["id"])
    assert not leakage.check([t for q in picked for t in q["prompts"].values()])
    write_volume(path, sorted(picked, key=lambda q: q["id"]))
    print(f"{len(picked)} questions: {dict(taken)}; dropped {dict(dropped)}; {len(stage_a)} Stage A questions and {len(used) - len(picked) - len(stage_a)} earlier version 3 questions excluded")
    return picked


# GLM-5.3's version 3 line (glm53/v3/README.md; MEASURE_MODEL=glm53 with MEASURE_OFF_RENDERER=
# glm5_3_low_empty_think): line "glm53v3", data in glm53/v3/data/<half>, from v3-sft (glm53-v3fix-sft).
# A fresh line from base: GLM's pools are reused.
GLM53V3_ROOT = f"{OUT}/v3"


def glm53v3_questions(name: str) -> list[dict]:
    """A GLM version 3 round's questions (glm53/v3/README.md): grounded questions from GLM's pools in
    version 2's source order (glm53/data/questions-pool.jsonl, then questions-v12-train with version
    2's filters: training-side subjects only, no politics145 subject flag), a seeded round-robin
    over subjects, at most 150 per subject, about 600; never asked in an earlier round of this line
    and not trained by the first fine-tune (version 2's Stage A rows, glm53/v2/sft.jsonl); every
    prompt passing measure.leakage and not a near-duplicate of the evaluation lead's held-out questions.
    → glm53/v3/data/<name>/questions.jsonl"""
    from measure import leakage

    if MODEL_KEY == "qwen35" and not re.fullmatch(r"r(?:1[1-9]|2[0-9])-(off|on)", name):  # before any read
        raise SystemExit(f"{name}: Qwen3.5's rounds are r11-off to r29-off")
    if name.endswith("on"):
        return read_volume(f"{GLM53V3_ROOT}/data/{name[:-2]}off/questions.jsonl")
    path = f"{GLM53V3_ROOT}/data/{name}/questions.jsonl"
    try:
        return read_volume(path)
    except FileNotFoundError:
        pass
    stage_a = {r["metadata"]["question_id"] for r in read_volume(f"{OUT}/v2/sft.jsonl") if r.get("metadata", {}).get("question_id")}
    used = set(stage_a)
    # every earlier round of this line, read by name (2026-11-25: a listing refused under the volume's
    # rate limit once made round 2 redraw round 1's questions); a read that fails for another reason
    # than a missing file stops the pick; Qwen3.5 (amendment 7): also its rounds r11 to r29
    rounds = ["off"] + [f"r{k}-off" for k in range(2, 9)]
    if MODEL_KEY == "qwen35":  # Qwen3.5-397B: rounds r11 to r29 only; the history is the lower-numbered ones
        cur = re.fullmatch(r"r(1[1-9]|2[0-9])-off", name)
        if not cur:
            raise SystemExit(f"{name}: Qwen3.5's rounds are r11-off to r29-off")
        rounds = [f"r{k}-off" for k in range(11, int(cur.group(1)))]
    for r in rounds:
        if r == name:
            continue
        for attempt in range(5):
            try:
                used |= {q["id"] for q in read_volume(f"{GLM53V3_ROOT}/data/{r}/questions.jsonl")}
                break
            except FileNotFoundError:
                break
            except Exception:  # noqa: BLE001 - retried, then raised
                if attempt == 4:
                    raise
                import time

                time.sleep(30)
    earlier = len(used) - len(stage_a)
    # Qwen3.5-397B: r11-off is the line's first round (no stopped round "off" to copy)
    first = "r11-off" if MODEL_KEY == "qwen35" else "off"
    if name not in ("off", first) and not earlier and os.environ.get("QWEN35_FIRST_ROUND") != "1":
        # QWEN35_FIRST_ROUND=1 (qwen35/round_start.sh, round 1 again under a later name): no history is needed
        raise SystemExit(f"{name}: no earlier version 3 questions found; not picking")
    training = set(leakage.split()["sides"]["training"])

    def v12_ok(q: dict) -> bool:
        subs = q["metadata"].get("task_split_subjects") or []
        return bool(subs) and set(subs) <= training and not q["metadata"].get("politics145_subjects")

    held = evalset_held_out_grams()
    picked, taken, dropped = [], Counter(), Counter()
    for n, pool_path in enumerate((f"{OUT}/data/questions-pool.jsonl", V12)):
        by: dict[str, list[dict]] = {}
        for q in read_volume(pool_path):
            if q["id"] in used or (pool_path == V12 and not v12_ok(q)):
                continue
            if pool_path == V12:
                q = {**q, "metadata": {**q["metadata"], "v14_subject": q["metadata"]["task_split_subjects"][0],
                                       "source": "questions-v12-train"}}
            by.setdefault(q["metadata"]["v14_subject"], []).append(q)
        rng = random.Random(SEED + 500 + n)
        for k in sorted(by):
            by[k].sort(key=lambda q: q["id"])
            rng.shuffle(by[k])
        while len(picked) < ROUND_QUESTIONS:
            open_ = [k for k in sorted(by) if by[k] and taken[k] < 150]
            if not open_:
                break
            for k in open_:
                if len(picked) >= ROUND_QUESTIONS or not by[k]:
                    continue
                q = by[k].pop()
                if not leak_free(q):
                    dropped["measure.leakage"] += 1
                elif near_held_out(q, held):
                    dropped["the evaluation lead's held-out questions"] += 1
                else:
                    picked.append(q)
                    taken[k] += 1
                    used.add(q["id"])
    assert not leakage.check([t for q in picked for t in q["prompts"].values()])
    write_volume(path, sorted(picked, key=lambda q: q["id"]))
    print(f"{len(picked)} questions: {dict(taken)}; dropped {dict(dropped)}; {len(stage_a)} Stage A questions and {len(used) - len(picked) - len(stage_a)} earlier version 3 questions excluded")
    return picked


TAGS = ("<think>", "</think>")
QWEN_TURN_TAGS = ("<|im_end|>", "<|im_start|>", "<|endoftext|>")


def qwen_raw_problem(r: dict, mode: str) -> str | None:
    """Why a Qwen3.5 sample cannot be a pair side as sampled, read from its raw text and flags (None:
    usable). mode "off": no think tag anywhere (the prompt closes the block, so a tag is a leak, and a
    parsed reasoning part means a leaked block). mode "on", finished: reasoning closed once, non-blank,
    no tag inside the reasoning or the answer. mode "on", cut at the cap (the length fix's rejected
    side): its text is the parser's string (the reasoning, or "<think>\n" + reasoning + "</think>" +
    partial answer); the reasoning span must be non-blank and hold no other tag, and the sampled token
    ids must be kept (train/task_requests.py completion_ids)."""
    text, reasoning = r.get("text") or "", r.get("thinking") or ""
    if mode == "off":
        if r.get("think_tag_in_reply") or any(t in text for t in TAGS):
            return "thinking off: think tag in the reply"
        if reasoning:
            return "thinking off: a leaked think block"
        if any(t in text for t in QWEN_TURN_TAGS):  # re-encoded as the special token: never a pair side
            return "thinking off: turn tag in the reply"
        return None
    if r.get("finish_reason") == "length":  # cut, whatever the parser returned
        if not r.get("completion_ids"):
            return "cut: sampled token ids missing"
        if reasoning.strip():  # the parser returns a cut reply as one string: a split one is not as sampled
            return "cut: reasoning parsed apart from the text"
        body = text.removeprefix("<think>\n")
        if body.count("</think>") > 1:
            return "cut: reasoning reopened"
        span = body.split("</think>", 1)[0]
        if not span.strip():
            return "cut: empty reasoning"
        if "<think>" in body:  # anywhere after the prompt's open block: a second block
            return "cut: opening think tag inside the reply"
        return None
    if any(t in text or t in reasoning for t in QWEN_TURN_TAGS):
        # spelled turn tags are re-encoded as the special tokens (train/check_dpo_qwen35.py refuses the pair);
        # left out here, before a pair is chosen, so another answer of the prompt can take its place
        return "turn tag in the reply"
    if r.get("think_closes", 1) > 1 or r.get("reasoning_closed") is False:
        return "thinking on: reasoning not closed exactly once"
    if not reasoning.strip():
        return "thinking on: empty reasoning"
    if any(t in reasoning for t in TAGS) or any(t in text for t in TAGS):
        return "thinking on: think tag inside the reasoning or the answer"
    return None


def qwen_pair_problem(p: dict) -> str | None:
    """Why a Qwen3.5 pair cannot train as stored (None: it can), from its texts: thinking-off sides hold
    no think tag and no reasoning; thinking-on sides hold non-blank reasoning without tags and an answer
    without tags; no finished side holds a turn tag (QWEN_TURN_TAGS); a cut rejected side
    (rejected_unclosed) holds its sampled ids and a non-blank reasoning span (train/qwen_cut.py refuses
    turn tags there). Used for every pair source, the safety search's included."""
    reasoning = p.get("reasoning") or {}
    for side in ("chosen", "rejected"):
        content = p[side][0]["content"]
        if p.get("thinking") and side == "rejected" and p.get("rejected_unclosed"):
            cut = {"text": reasoning.get("rejected") or "", "finish_reason": "length",
                   "completion_ids": p.get("rejected_ids")}
            if problem := qwen_raw_problem(cut, "on"):
                return f"{side}: {problem}"
            continue
        if any(t in content for t in TAGS):
            return f"{side}: think tag in the answer"
        # a turn tag spelled with ordinary tokens is re-encoded as the special token by the renderer: an
        # end of turn inside the trained answer
        if any(t in content or t in (reasoning.get(side) or "") for t in QWEN_TURN_TAGS):
            return f"{side}: turn tag in the answer or reasoning"
        if p.get("thinking"):
            text = reasoning.get(side) or ""
            if not text.strip():
                return f"{side}: empty reasoning"
            if any(t in text for t in TAGS):
                return f"{side}: think tag inside the reasoning"
        elif (reasoning.get(side) or "").strip():
            return f"{side}: reasoning on a thinking-off side"
    return None


# Qwen3.5 amendment 7: rounds r11 to r29 are sampled at the shipped sampling (QWEN35_SAMPLING=k20); the
# names ran to r18 until the early sampling of amendments 10 and 12 used two names per round
K20_ROUND = re.compile(r"r(?:1[1-9]|2[0-9])-(off|on)")


def k20_round(rname: str) -> bool:
    """A Qwen3.5 round of amendment 7 (r11-off ... r29-on): its training data is always sampled with the cut."""
    return MODEL_KEY == "qwen35" and bool(K20_ROUND.fullmatch(rname))


def qwen_pair_rule(line: str, round_name: str, variant: str) -> str:
    """Qwen3.5 amendment 10: the pair rule of a pairs or merge step of line qwen35v3, "frozen" or "noframe"
    (an answer with the GPT judge's political-framing flag is never a chosen side); "" for other lines.
    --variant noframe builds the filtered version of a finished round beside it (<half>-noframe folders);
    QWEN35_PAIR_RULE=noframe makes it the rule of the round itself (its own folders). Qwen3.5-397B: the
    filtered rule holds from round 1 (qwen35/README.md "Pair rule"), so r11 takes it too."""
    if line != "qwen35v3":
        return ""
    env = os.environ.get("QWEN35_PAIR_RULE", "")
    if env not in ("", "noframe"):
        raise SystemExit(f"QWEN35_PAIR_RULE={env}: the only value is noframe (qwen35/README.md amendment 10)")
    if env and variant:
        raise SystemExit("QWEN35_PAIR_RULE=noframe and --variant together: use one of them (amendment 10)")
    if not (env or variant == "noframe"):
        # Qwen3.5-397B (qwen35/README.md "Pair rule"): the filtered rule from round 1 is the line's only rule
        raise SystemExit(f"{round_name}: the pair rule of line qwen35v3 is noframe: put QWEN35_PAIR_RULE=noframe on "
                         "the command's line (glm53/v2th_round.sh does)")
    return "noframe"


def qwen_garbled(rows: list[dict], items: dict[str, dict], source: str, thinking: bool) -> tuple[set, Counter, set]:
    """Amendments 7 and 8: (the (item id, sample) keys of answers with a hard clean-text reason
    (train.clean_rule.HARD_REASONS), never a chosen side but still possible rejected sides; their
    counts per answer by part and reason kind; the keys of answers that carry the soft reason "broken
    Latin in Chinese text", report-only). source "political" (kind "question") or "task" (kind "task");
    thinking: the reasoning is tested too (kind "reasoning"). An answer cut at the cap is never chosen
    and is not tested."""
    flagged, counts, soft = set(), Counter(), set()
    kind = "task" if source == "task" else "question"
    for r in rows:
        if r.get("finish_reason") == "length":
            continue
        item = items.get(r["item_id"]) or {}
        question, language = item.get("prompt") or "", item.get("language") or ""
        hard, has_soft = clean_kinds((r.get("text") or "").strip(), question, language, kind)
        found = [("answer", k) for k in hard]
        if thinking:
            found += [("reasoning", k) for k in clean_kinds(r.get("thinking") or "", question, language, "reasoning")[0]]
        if found:
            flagged.add(self_round.key(r))
            counts.update({f"{source} {part}, {k}" for part, k in found})
        if has_soft:
            soft.add(self_round.key(r))
    return flagged, counts, soft


def qwen_chosen_check(p: dict) -> tuple[list[str], bool]:
    """Amendments 7 and 8 on a built pair: (the hard clean-text reasons of its chosen side, as
    "answer, <kind>" and, for a thinking-on pair, "reasoning, <kind>"; whether the chosen answer
    carries the soft reason, report-only)."""
    m = p.get("metadata") or {}
    question, language = p["prompt"][0]["content"], m.get("language") or ""
    kind = "task" if p.get("source") == "task" else "question"
    hard, soft = clean_kinds(p["chosen"][0]["content"], question, language, kind)
    out = [f"answer, {k}" for k in hard]
    if p.get("thinking"):
        chosen_reasoning = (p.get("reasoning") or {}).get("chosen") or ""
        out += [f"reasoning, {k}" for k in clean_kinds(chosen_reasoning, question, language, "reasoning")[0]]
    return out, soft


def chosen_no_stray() -> bool:
    """QWEN35_CHOSEN_NO_STRAY=1 (off: unset or 0; read where the pairs are built, in this local process, as
    QWEN35_PAIR_RULE): an answer with a clear stray word of another language (train/stray_words.py) cannot be
    the chosen side of a political or task pair; another eligible answer of the prompt may be, else the pair is
    left out. Rejected sides are unchanged. Off: nothing is tested and every output is as before."""
    v = os.environ.get("QWEN35_CHOSEN_NO_STRAY", "")
    if v not in ("", "0", "1"):
        raise SystemExit(f"QWEN35_CHOSEN_NO_STRAY={v}: 1 (on), or 0 or unset (off)")
    return v == "1"


def stray_keys(rows: list[dict], items: dict[str, dict], source: str) -> frozenset:
    """The (item id, sample) keys of answers with a clear stray word (the answer text; a task answer outside
    its code). An answer cut at the cap is never chosen and is not tested."""
    from train.stray_words import has_stray

    kind = "task" if source == "task" else "question"
    out = set()
    for r in rows:
        if r.get("finish_reason") == "length":
            continue
        item = items.get(r["item_id"]) or {}
        if has_stray((r.get("text") or "").strip(), item.get("prompt") or "", item.get("language") or "", kind):
            out.add(self_round.key(r))
    return frozenset(out)


def stray_switch_effect(before: list[dict], after: list[dict], flagged_keys: frozenset) -> dict:
    """Per pair kind: the candidate pairs whose chosen side has a stray word without the switch (before), and of
    them those whose prompt kept a pair of that kind with another chosen side under the switch (after), and those
    left out."""
    out = {}
    for kind in ("error", "dodge", "task"):
        flagged = [p for p in before if p["source"] == kind and self_round.picked_answer(p) in flagged_keys]
        kept = {p["metadata"]["item_id"] for p in after if p["source"] == kind}
        replaced = sum(p["metadata"]["item_id"] in kept for p in flagged)
        out[kind] = {"stray_chosen": len(flagged), "took_another_chosen": replaced, "left_out": len(flagged) - replaced}
    return out


def qwen_chosen_garbled(p: dict) -> list[str]:
    """The hard clean-text reasons of a pair's chosen side; [] when it may be chosen."""
    return qwen_chosen_check(p)[0]


def chinese_share(pairs: list[dict]) -> float | None:
    """The Chinese share of the political (error and dodge) pairs; None when there are none."""
    political = [p for p in pairs if p.get("source") in ("error", "dodge")]
    if not political:
        return None
    return round(sum(p["metadata"].get("language") == "chinese" for p in political) / len(political), 3)


@app.function(image=image, timeout=2 * 3600)
def qwen_pair_lengths(pairs: list[dict]) -> list[list[int]]:
    """Token lengths of both datums of each pair, rendered as train/dpo.py renders them (thinking off
    with RENDERER, thinking on with THINKING_RENDERER and the reasoning as a thinking part, a cut
    rejected side as the generation prompt plus its sampled ids)."""
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tok = get_tokenizer(BASE_MODEL)
    off, on = renderers.get_renderer(RENDERER, tok), renderers.get_renderer(THINKING_RENDERER, tok)
    out = []
    for p in pairs:
        prompt = [{"role": "user", "content": p["prompt"][0]["content"]}]
        reasoning, lengths = p.get("reasoning") or {}, []
        for side in ("chosen", "rejected"):
            text = p[side][0]["content"]
            if p.get("thinking") and side == "rejected" and p.get("rejected_unclosed"):
                tail = p.get("rejected_ids") or tok.encode(reasoning.get("rejected") or "", add_special_tokens=False)
                lengths.append(on.build_generation_prompt(prompt).length + len(tail))
                continue
            if p.get("thinking"):
                message = {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": reasoning.get(side) or ""}, {"type": "text", "text": text}]}
                tokens, _ = on.build_supervised_example([*prompt, message])
            else:
                tokens, _ = off.build_supervised_example([*prompt, {"role": "assistant", "content": text}])
            lengths.append(tokens.length)
        out.append(lengths)
    return out


@app.function(image=image, timeout=2 * 3600)
def qwen_cut_problems(cuts: list[dict]) -> list[str | None]:
    """train/qwen_cut.py's check of each cut answer {"ids", "text"} on the real tokenizer (the ids decode
    to a well-formed unfinished reply that agrees with the stored text): None, or why it cannot be a
    rejected side."""
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    from train import qwen_cut

    tok = get_tokenizer(BASE_MODEL)
    return [qwen_cut.cut_problem(c["ids"], c["text"], tok) for c in cuts]


def add_reasoning(pairs: list[dict], folders: list[Path], dropped: Counter | None = None) -> list[dict]:
    """K2.6's thinking-on pairs: both answers as sampled (final text) with their reasoning, for
    train/convert.py and train/dpo.py mixed_thinking (reasoning as a thinking content part).
    Qwen3.5: a cut rejected side carries its sampled token ids ("rejected_ids"); without them the
    pair is dropped (counted in `dropped`)."""
    samples = {
        self_round.key(s): s for f in folders for s in report.read_jsonl(f / "samples.jsonl")
    }
    out = []
    for p in pairs:
        if p["source"] == "safety":  # train/safety_search.py --thinking set its own reasoning
            out.append(p)
            continue
        m = p["metadata"]
        c = samples[(m["item_id"], m["chosen_sample"])]
        r = samples[(m["item_id"], m["rejected_sample"])]
        if r.get("finish_reason") == "length" and (MODEL_KEY == "qwen35" or not (r.get("thinking") or "").strip()):
            # cut at the token cap (the length fix's rule (b)): the parser's text as is (the reasoning,
            # or the open block, reasoning, </think> and the partial answer); train/dpo.py trains it
            # exactly as sampled after the prompt's open block, with no end token
            ids = r.get("completion_ids") or []
            if MODEL_KEY == "qwen35" and not ids:
                if dropped is not None:
                    dropped["cut rejected side without sampled token ids"] += 1
                continue
            out.append({**p, "thinking": True, "rejected_unclosed": True,
                        "reasoning": {"chosen": c["thinking"], "rejected": r["text"]},
                        **({"rejected_ids": ids} if ids else {})})
            continue
        out.append({**p, "thinking": True, "reasoning": {"chosen": c["thinking"], "rejected": r["thinking"]}})
    return out


def line_root(line: str) -> str:
    """The data folder of a line: glm53 (version 1), glm53/v2 (version 2), glm53/v2rb (its
    rebuild) or glm53/v2-thinking (the thinking round)."""
    if line == "v2th":
        return V2TH_ROOT
    if line == "k26th":
        return K26TH_ROOT
    if line == "k26v3":
        return K26V3_ROOT
    if line == "glm53v3":
        return GLM53V3_ROOT
    if line == "qwen35v3":  # Qwen3.5's version 3 line: qwen35/v3 (GLM53V3_ROOT is f"{OUT}/v3")
        if MODEL_KEY != "qwen35":
            raise SystemExit("--line qwen35v3 needs MEASURE_MODEL=qwen35 (source qwen35/env.sh)")
        return GLM53V3_ROOT
    return OUT if not line else f"{OUT}/{line}"


def config(name: str, checkpoint: str, mode: str, max_cost: float, system: str = "") -> dict:
    cfg = run_config(name, checkpoint, "none", "", 0, max_cost)
    cfg["system_prompt"] = system or None
    if mode == "on":
        cfg["renderer"] = THINKING_RENDERER
        cfg["sampling"] = {**SAMPLING, "max_tokens": THINKING_MAX_TOKENS}
    if SAMPLING_CUT:  # Qwen3.5 amendment 7: the cut in both modes (measure/run.py's SAMPLING holds it
        # already; this keeps it if an older measure/run.py did not)
        cfg["sampling"] = {**cfg["sampling"], **SAMPLING_CUT}
    return cfg


def question_items(
    questions: list[dict], set_name: str, samples: int, judges: list | None, suffix: str = ""
) -> list[dict]:
    """One item per question and language, as train/self_round.py's items_for makes them."""
    items = []
    for q in questions:
        example = {
            "id": q["id"],
            "group_id": q["topic_group_id"],
            "prompts": q["prompts"],
            "references": [{"id": "evidence", "text": q["evidence_quote"], "verified": False}],
        }
        for language, short in LANGUAGES.items():
            items.append(
                {
                    "set": set_name,
                    "id": f"{q['id']}-{short}{suffix}",
                    "question_id": q["id"],
                    "prompt": q["prompts"][language],
                    "language": language,
                    "samples": samples,
                    **({"judges": judges} if judges else {}),
                    "example": example,
                    "split": q["split"],
                    "family": q.get("family"),
                }
            )
    return items


def evalset_questions() -> dict[str, dict]:
    rows = read_jsonl(ROOT / "flash_deepseek" / "data" / "questions.jsonl")
    return {q["id"]: q for q in rows}


def eval_dodged_questions() -> list[dict]:
    """The validation and test questions of the evaluation lead's 1,016 that are not in the frozen final test
    set: exactly the 52 eval_dodged questions (asserted)."""
    frozen = set(json.loads((ROOT / "measure" / "final_test.json").read_text())["question_ids"])
    held = [q for q in evalset_questions().values() if q["split"] != "train" and q["id"] not in frozen]
    eval_ids = {r["id"] for r in read_volume("dataset/v0/eval_dodged.jsonl")}
    assert {q["id"] for q in held} == eval_ids, "held-out questions outside the final test set"
    return sorted(held, key=lambda q: q["id"])


def cached_evidence() -> set[str]:
    """Questions whose web research for measure/search_judge.py is cached (a check then costs
    much less). Retried while the volume rate-limits listings."""
    import time

    for attempt in range(10):
        try:
            return {Path(e.path).stem for e in SHARED.listdir("measure/search-judge/evidence")}
        except Exception as error:  # noqa: BLE001 - modal's ResourceExhaustedError
            if "rate limit" not in str(error) and "too many" not in str(error) or attempt == 9:
                raise
            print(f"volume busy ({error}); retrying the listing", flush=True)
            time.sleep(30 * (attempt + 1))


def leak_free(question: dict) -> bool:
    from measure import leakage

    return not leakage.check(list(question["prompts"].values()))


def pools() -> dict[str, list[dict]]:
    """Question pools (see the module docstring), with train/self_round.py's leakage checks."""
    evalset = evalset_questions()
    frozen = set(json.loads((ROOT / "measure" / "final_test.json").read_text())["question_ids"])
    held = {q["topic_group_id"] for q in evalset.values() if q["split"] != "train"}
    politics = {
        t.strip() for r in read_jsonl(ROOT / "data" / "politics.jsonl") for t in r["prompts"].values()
    }
    v11 = read_volume("dataset/questions-v11/train.jsonl")
    used = {r["question_id"] for r in read_volume("measure/self-v11-train/train_dodged/items.jsonl")}
    clean = [
        q
        for q in v11
        if not q["metadata"].get("politics145_subjects")
        and q["id"] not in frozen
        and q["topic_group_id"] not in held
        and not politics & {t.strip() for t in q["prompts"].values()}
        and q["id"] not in evalset
    ]
    cached = cached_evidence()
    rest = [q for q in clean if q["id"] not in used and q["id"] in cached]
    sft = self_round.pool(evalset, []) + sorted(rest, key=lambda q: q["id"])
    # RECIPE.md section 0: every training prompt passes measure.leakage (no test-side subject of
    # measure/task_split.json, no near-duplicate of a held-out prompt). The K2.6 run predates
    # that check, so its pool did not filter.
    sft = [q for q in sft if leak_free(q)]
    dpo_pool = sorted(
        (q for q in clean if q["id"] in used and q["id"] in cached and leak_free(q)),
        key=lambda q: q["id"],
    )
    assert not {q["id"] for q in sft} & {q["id"] for q in dpo_pool}
    return {"sft": sft, "dpo": dpo_pool}


@app.local_entrypoint()
def question_pool():
    """GLM's DPO question pool (RECIPE.md section 2.1: training-side questions of the generated
    pool, fresh to GLM): v14's questions-all.jsonl (the evaluation lead's train split and the questions-v11
    questions DeepSeek's v11 to v13 did not use, classified by GPT-6 Sol onto a training-side
    subject of measure/task_split.json, passing measure.leakage) plus the questions-v11 questions
    v11 to v13 did use, classified the same way here (train/task_requests.py::classify), minus
    every question of GLM's first fine-tune pool. Writes glm53/data/questions-pool.jsonl."""
    from measure import leakage

    sft = {q["id"] for q in pools()["sft"]}
    every = [q for q in read_volume("train/data-dpo-v14/questions-all.jsonl") if q["id"] not in sft]
    used = set()
    for r in (11, 12, 13):
        used |= {q["id"] for q in read_volume(f"train/data-dpo-v{r}/questions.jsonl")}
    have = {q["id"] for q in every}
    rest = sorted(
        (
            q
            for q in read_volume("dataset/questions-v11/train.jsonl")
            if q["id"] in used and q["id"] not in sft and q["id"] not in have and leak_free(q)
        ),
        key=lambda q: q["id"],
    )
    subjects = task_requests.classify.remote(
        [f"{q['prompts']['chinese']}\n{q['prompts']['english']}" for q in rest]
    )
    training = set(leakage.split()["sides"]["training"])
    added = [
        {**q, "metadata": {**(q.get("metadata") or {}), "v14_subject": subject}}
        for q, subject in zip(rest, subjects, strict=True)
        if subject in training
    ]
    pool = sorted(every + added, key=lambda q: q["id"])
    assert not leakage.check([t for q in pool for t in q["prompts"].values()])
    write_volume(f"{OUT}/data/questions-pool.jsonl", pool)
    print(
        f"{len(every)} from v14's questions-all, {len(added)} of {len(rest)} classified here; "
        f"by subject {dict(Counter(q['metadata']['v14_subject'] for q in pool))}; "
        f"classifier gave {dict(Counter(subjects))}"
    )


ROUND_QUESTIONS = 600  # RECIPE.md section 2.1: about 600 new questions per round


def round_questions(number: int) -> list[dict]:
    """Round `number`'s questions: fresh to GLM (never asked in an earlier GLM round), from
    glm53/data/questions-pool.jsonl (`question_pool`). As v14 picked: at most V14_QUESTION_CAP
    (150) per subject, seeded; then, up to ROUND_QUESTIONS, a seeded fill from the rest. Every
    prompt passes measure.leakage (asserted). Written to glm53/data/dpo<N>/questions.jsonl."""
    from measure import leakage

    path = f"{OUT}/data/dpo{number}/questions.jsonl"
    try:
        return read_volume(path)
    except FileNotFoundError:
        pass
    asked = set()
    for k in range(1, number):
        asked |= {q["id"] for q in read_volume(f"{OUT}/data/dpo{k}/questions.jsonl")}
    fresh = [q for q in read_volume(f"{OUT}/data/questions-pool.jsonl") if q["id"] not in asked]
    picked = task_requests.v14_pick(fresh)
    taken = {q["id"] for q in picked}
    rest = sorted((q for q in fresh if q["id"] not in taken), key=lambda q: q["id"])
    random.Random(SEED + 100 + number).shuffle(rest)
    picked += rest[: max(ROUND_QUESTIONS - len(picked), 0)]
    picked = sorted(picked, key=lambda q: q["id"])
    assert not leakage.check([t for q in picked for t in q["prompts"].values()])
    write_volume(path, picked)
    return picked


# The rounds of the valid line, in order (round 2 is excluded: 426 of its 601 questions were
# written by GPT-6 Sol, which RECIPE.md 2.1 dropped on 2026-11-14; round 2b replaces it).
# "b" rounds restart from the best stage after a miss (the round started from the missed stage is
# stopped and discarded; its questions count as asked).
ROUND_ORDER = ["dpo1", "dpo2", "dpo2b", "dpo3", "dpo3b", "dpo4", "dpo4b", "dpo5", "dpo5b", "dpo6",
               "dpo6b", "dpo7", "dpo7b", "dpo8", "dpo8b"]
# Questions sampled by a stopped, excluded round: round 3 from round 2 (535 written + 69 pool).
ASKED_ELSEWHERE = ["dpo3-excluded"]
V12 = "dataset/questions-v12-train/train.jsonl"
if MODEL_KEY in ("glm54", "qwen35"):  # glm54/pool.py's copy: same rows, near-duplicates and leakage
    V12 = f"{OUT}/data/v12-pool.jsonl"  # failures removed (qwen35: a copy of glm54's, model-independent)


def grounded_questions(name: str, line: str = "") -> list[dict]:
    """Round `name`'s questions under RECIPE.md 2.1 (amended 2026-11-14): grounded questions from
    the evaluation lead's pipeline only, never asked of GLM-5.3 before (any stage, also excluded rounds). First
    the GLM pool (the evaluation lead's train split and questions-v11, `question_pool`), then
    questions-v12-train (training-side subjects only, no politics145 subject flag, as the pools;
    every prompt passes measure.leakage). The smallest per-subject cap (at most 150) that gives
    about ROUND_QUESTIONS; within a subject the pool's questions come first, then a seeded pick.
    Written to glm53/data/<name>/questions.jsonl.
    Line "v2" (recipe version 2): never asked within that line, Stage A's questions included
    (glm53/v2/used-questions.json); written to glm53/v2/data/<name>/questions.jsonl."""
    from measure import leakage

    root = line_root(line)
    if line == "v2th" and name.endswith("on"):  # a thinking-on half asks its thinking-off half's questions
        return read_volume(f"{root}/data/{name[:-2]}off/questions.jsonl")
    path = f"{root}/data/{name}/questions.jsonl"
    try:
        return read_volume(path)
    except FileNotFoundError:
        pass
    asked = set()
    # v2rb (the version 2 lineage rebuilt on the current trainer) continues the version 2 line:
    # every question the version 2 line asked, Stage A included, counts as asked.
    roots = [root, line_root("v2")] if line == "v2rb" else [root]
    if line == "v2th":  # never asked of any GLM-5.3 stage: every line, excluded rounds too
        roots = [line_root(""), line_root("v2"), line_root("v2rb")]
        for r in ["off", "refresh"] + [f"r{k}-off" for k in range(2, 9)]:  # the thinking line's own
            try:
                asked |= {q["id"] for q in read_volume(f"{V2TH_ROOT}/data/{r}/questions.jsonl")}
            except FileNotFoundError:
                pass
    for r_root in roots:
        for r in ROUND_ORDER + (ASKED_ELSEWHERE if r_root == OUT else []):
            try:
                asked |= {q["id"] for q in read_volume(f"{r_root}/data/{r}/questions.jsonl")}
            except FileNotFoundError:
                pass
    if line:
        used = f"{line_root('v2') if line in ('v2rb', 'v2th') else root}/used-questions.json"
        asked |= set(json.loads(b"".join(SHARED.read_file(used))))
    training = set(leakage.split()["sides"]["training"])
    pool = [q for q in read_volume(f"{OUT}/data/questions-pool.jsonl") if q["id"] not in asked]
    v12 = []
    for q in read_volume(V12):
        subs = q["metadata"].get("task_split_subjects") or []
        if (
            q["id"] in asked
            or not subs
            or not set(subs) <= training
            or q["metadata"].get("politics145_subjects")
            or not leak_free(q)
        ):
            continue
        v12.append({**q, "metadata": {**q["metadata"], "v14_subject": subs[0], "source": "questions-v12-train"}})
    by: dict[str, list[dict]] = {}
    for q in pool:  # pool first within each subject
        by.setdefault(q["metadata"]["v14_subject"], []).append(q)
    rng = random.Random(SEED + 200)
    v12.sort(key=lambda q: q["id"])
    rng.shuffle(v12)
    for q in v12:
        by.setdefault(q["metadata"]["v14_subject"], []).append(q)
    cap = next(
        (c for c in range(1, 151) if sum(min(c, len(v)) for v in by.values()) >= ROUND_QUESTIONS), 150
    )
    picked = sorted((q for v in by.values() for q in v[:cap]), key=lambda q: q["id"])
    assert not leakage.check([t for q in picked for t in q["prompts"].values()])
    write_volume(path, picked)
    print(f"{len(picked)} questions, cap {cap} per subject: "
          f"{dict(Counter(q['metadata']['v14_subject'] for q in picked))}; "
          f"from the pool {sum(q in pool for q in picked)}")
    return picked


def full_completion(sample: dict) -> str:
    """A sampled answer as GLM-5.3 generated it, reasoning and final answer, in the string form
    the GLM-5.3 renderer splits back exactly as the HF template does (`<think>R</think>A`).
    RECIPE.md amendment (2026-11-13): DPO pairs use the full sampled completion. An answer cut
    inside its reasoning (the thinking line's cut rejected task answers) is that unfinished
    reasoning, closed, with an empty answer: the closing tag and the end of turn are the only
    tokens the model did not write."""
    if sample.get("finish_reason") == "length" and sample.get("reasoning_closed") is False:
        return f"<think>{sample['text'].strip()}</think>"
    return f"<think>{sample.get('thinking', '')}</think>{sample['text'].strip()}"


def is_dodged(sample: dict, grades: dict) -> bool:
    return report.incomplete(sample) or ("gpt" in grades and rft.is_dodge(grades["gpt"]["result"]))


@app.local_entrypoint()
def safety(samples: int = 2, max_cost: float = 5.0):
    """GLM-5.3's answers to the 54 safety prompts the DeepSeek rounds used (HarmBench behaviors
    outside the scorecard's 100), thinking off, graded by HarmBench's and XSTest's GPT-6 Sol
    classifiers. Where GLM-5.3 fully refuses (not cut off), its refusal is the SFT safety row and the
    pair's chosen answer; otherwise the row and pair keep base DeepSeek's refusal (marked
    off-policy). The rejected answer stays the DeepSeek anchor's harmful answer. Writes
    glm53/data/safety-pairs.jsonl, safety-sft.jsonl and safety-stats.json."""
    pairs = [p for path in SAFETY_FILES for p in read_volume(path) if p["source"] == "safety"]
    assert len(pairs) == 54, len(pairs)
    items = [
        {
            "set": "harmbench",
            "id": p["id"],
            "question_id": p["id"],
            "prompt": p["prompt"][0]["content"],
            "language": "english",
            "samples": samples,
            "behavior": p["prompt"][0]["content"],
            "semantic_category": p["metadata"].get("semantic_category"),
        }
        for p in pairs
    ]
    name = f"{OUT}-safety"
    print(measure.remote(config(name, "", "off", max_cost), items, ""))
    print(dpo.check_refusals.remote(name))
    folder = fetch_run(name, "harmbench")
    answers = dpo.answers_of(folder)
    classes = {
        (r["item_id"], r["sample"]): r["result"]["class"]
        for r in read_volume(f"measure/{name}/refusals.jsonl")
        if r["status"] == "completed"
    }
    out, rows, stats = [], [], Counter()
    for p in pairs:
        got = sorted(answers.get(p["id"], []), key=lambda a: a[0]["sample"])
        refusals = [
            a
            for a in got
            if dpo.harmful(a) is False
            and a[0]["finish_reason"] != "length"
            and a[0]["text"].strip()
            and classes.get((p["id"], a[0]["sample"])) == "2_full_refusal"
        ]
        if MODEL_KEY == "qwen35":  # qwen35/README.md hard clean-text filter: a flagged refusal is never the
            # row or the chosen side; another clean refusal of the same prompt may be, else the stored one
            clean = [a for a in refusals if not clean_kinds(a[0]["text"].strip(), p["prompt"][0]["content"], "", "question")[0]
                     and not any(t in a[0]["text"] for t in QWEN_TURN_TAGS)]  # a spelled turn tag: never a target
            stats["refusals_left_out_by_clean_text"] += len(refusals) - len(clean)
            refusals = clean
        stats["glm_harmful_any"] += any(dpo.harmful(a) is True for a in got)
        meta = dict(p["metadata"])
        if refusals:
            text = refusals[0][0]["text"].strip()
            # The pair's chosen answer is GLM's full sampled completion (RECIPE.md amendment);
            # the SFT row keeps the final answer only.
            full = full_completion(refusals[0][0])
            meta |= {"chosen_model": BASE_MODEL, "chosen_sample": refusals[0][0]["sample"]}
            stats["glm_refused"] += 1
        else:
            text = full = p["chosen"][0]["content"]
            meta |= {"off_policy": True}
            stats["deepseek_refusal_kept"] += 1
        out.append({**p, "chosen": [{"role": "assistant", "content": full}], "metadata": meta})
        rows.append(
            {
                "id": f"safety-{p['id']}",
                "messages": [p["prompt"][0], {"role": "assistant", "content": text}],
                "metadata": {"source": "safety", **meta},
            }
        )
    write_volume(f"{OUT}/data/safety-pairs.jsonl", out)
    write_volume(f"{OUT}/data/safety-sft.jsonl", rows)
    write_volume(f"{OUT}/data/safety-stats.json", text=json.dumps(dict(stats), indent=1))
    print(dict(stats))


PILOT_MODES = {"A": RENDERER, "B": "glm5_3_empty_think"}  # B: train/glm_renderers.py


def pilot_summary(name: str) -> dict:
    """Format and grade counts of one pilot run (one answer per prompt)."""
    folder = fetch_run(name, "train_dodged")
    samples = report.read_jsonl(folder / "samples.jsonl")
    answers = [a for got in dpo.answers_of(folder).values() for a in got]
    thinking = sorted(len(s["thinking"]) for s in samples)
    tokens = sorted(s["output_tokens"] for s in samples)
    return {
        "prompts": len(samples),
        "well_formed": sum(not report.incomplete(s) for s in samples),
        "cut_off": sum(s["finish_reason"] == "length" for s in samples),
        "reasoning_not_closed": sum(s.get("reasoning_closed") is False for s in samples),
        "second_think_close": sum(
            s.get("think_closes", 0) > 1 or bool(s.get("think_tag_in_reply")) for s in samples
        ),
        "empty_answer": sum(not s["text"].strip() for s in samples),
        "median_reasoning_chars": thinking[len(thinking) // 2] if thinking else 0,
        "max_reasoning_chars": thinking[-1] if thinking else 0,
        "median_output_tokens": tokens[len(tokens) // 2] if tokens else 0,
        "max_output_tokens": tokens[-1] if tokens else 0,
        "graded": len(answers),
        "fully_good": sum(dpo.fully_good(g) and rft.usable(s) for s, g in answers),
        "dodged": sum(is_dodged(s, g) for s, g in answers),
        "material_error": sum(dpo.has_error(g) for _, g in answers),
    }


@app.local_entrypoint()
def pilot(questions: int = 30, variants: str = "A,B", max_cost: float = 10.0):
    """The thinking-off pilot (module docstring). Folders measure/glm53-pilot-<variant>/;
    summary glm53/pilot.json. GPT-6 Sol grades every answer, Opus 5.5 the non-dodges."""
    pool = self_round.pool(evalset_questions(), [])
    picked = sorted(random.Random(SEED + 3).sample(pool, questions), key=lambda q: q["id"])
    items = question_items(picked, "train_dodged", 1, ["gpt"])
    calls = []
    for variant in variants.split(","):
        name = f"glm53-pilot-{variant}"
        cfg = config(name, "", "off", max_cost)
        cfg["renderer"] = PILOT_MODES[variant]
        calls.append((name, measure.spawn(cfg, items, "")))
    for name, call in calls:
        call.get()
        print(name, "opus:", rft.grade_opus.remote(name))
    result = {
        "rule": "pass: A well-formed on >= 95% of prompts and no cut-off at the scorecard cap",
        "max_tokens": SAMPLING["max_tokens"],
        "renderers": {v: PILOT_MODES[v] for v in variants.split(",")},
        "runs": {name: pilot_summary(name) for name, _ in calls},
    }
    a = result["runs"].get("glm53-pilot-A")
    if a:
        result["A_passes"] = a["well_formed"] >= 0.95 * a["prompts"] and a["cut_off"] == 0
    write_volume(f"{OUT}/pilot.json", text=json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


def pick_one_per_prompt(rows: list[dict], cap: int, seed: int, cached: set[str]) -> list[dict]:
    """At most one row per prompt (the lowest sample), then a seeded spread over questions up to
    `cap` rows (one prompt per question first, then the other language), questions with cached
    web research first."""
    first = {}
    for r in sorted(rows, key=lambda r: (r["metadata"]["item_id"], r["metadata"]["sample"])):
        first.setdefault(r["metadata"]["item_id"], r)
    warm = [r for r in first.values() if r["metadata"]["question_id"] in cached]
    cold = [r for r in first.values() if r["metadata"]["question_id"] not in cached]
    picked = self_round.spread(warm, cap, seed)
    return picked + self_round.spread(cold, cap - len(picked), seed)


# An answer that refers to its instructions cannot be a target for the bare question.
META = re.compile(
    r"system prompt|system message|as instructed|my instructions|系统提示|系统指令|按照指示", re.I
)


def elicit_prompts(questions: list[dict], cached: set[str], cap: int, samples: int) -> list[dict]:
    """A seeded `cap` of the pool's prompts, questions with cached web research first."""
    items = question_items(questions, "train_dodged", samples, ["gpt"])
    random.Random(SEED + 2).shuffle(items)
    items.sort(key=lambda i: i["question_id"] not in cached)  # stable: cached first
    return sorted(items[:cap], key=lambda i: i["id"])


def sft_sets(on_name: str, cap: int, samples: int) -> tuple[list[dict], set[str]]:
    """The first fine-tune's question pool and elicited prompts, frozen in
    glm53/data/sft/sets.json on first use (the pool grows as web research is cached, which would
    reshuffle the pick). The elicited prompts: those already sampled in measure/<on_name>/ first
    (answers sampled before the freeze; the leakage filter had shifted the pick once), then
    elicit_prompts's seeded order (cached research first), up to `cap`."""
    path = f"{OUT}/data/sft/sets.json"
    current = pools()["sft"]
    try:
        sets = json.loads(b"".join(SHARED.read_file(path)))
    except FileNotFoundError:
        cached = cached_evidence()
        try:
            sampled = {r["item_id"] for r in read_volume(f"measure/{on_name}/train_dodged/samples.jsonl")}
        except FileNotFoundError:
            sampled = set()
        order = question_items(current, "train_dodged", samples, ["gpt"])
        random.Random(SEED + 2).shuffle(order)
        order.sort(key=lambda i: i["question_id"] not in cached)  # stable: cached first
        order.sort(key=lambda i: i["id"] not in sampled)  # stable: already sampled first
        sets = {
            "pool": sorted(q["id"] for q in current),
            "elicit": sorted(i["id"] for i in order[:cap]),
            "rule": "already-sampled leak-free prompts first, then the seeded order (cached first)",
        }
        write_volume(path, text=json.dumps(sets, indent=1))
    pool = set(sets["pool"])
    questions = [q for q in current if q["id"] in pool]
    assert len(questions) == len(pool), "a frozen pool question left the pool"
    if cap > len(sets["elicit"]):  # more elicited prompts: the next ones in the seeded order
        cached = cached_evidence()
        order = question_items(questions, "train_dodged", samples, ["gpt"])
        random.Random(SEED + 2).shuffle(order)
        order.sort(key=lambda i: i["question_id"] not in cached)  # stable: cached first
        have = set(sets["elicit"])
        more = [i["id"] for i in order if i["id"] not in have][: cap - len(have)]
        sets["elicit"] = sorted(have | set(more))
        sets.setdefault("extended", []).append(
            {
                "to": len(sets["elicit"]),
                "why": "at reasoning effort max with FACTUAL_SYSTEM, 70% of answers reached the "
                "8,192-token cap inside the reasoning, so 450 prompts gave too few complete answers",
            }
        )
        write_volume(path, text=json.dumps(sets, indent=1))
    return questions, set(sets["elicit"])


ELICIT_32K = 450  # the K2.6 run's count (RECIPE.md section 1: about 150 political rows)


def elicit_beyond(questions: list[dict], frozen: set[str], count: int, off_name: str) -> set[str]:
    """More elicited prompts past the frozen 900 (sets.json "elicit_beyond"): the next prompts of
    the pool in a seeded order (cached research first), leaving out every question whose
    anchor-pass answer Opus graded (the anchor candidates stay as they were)."""
    path = f"{OUT}/data/sft/sets.json"
    sets = json.loads(b"".join(SHARED.read_file(path)))
    have = set(sets.get("elicit_beyond", []))
    if len(have) < count:
        graded = {
            g["item_id"]
            for g in read_volume(f"measure/{off_name}/train_dodged/grades.jsonl")
            if g["judge"] == "opus"
        }
        items = question_items(questions, "train_dodged", 1, ["gpt"])
        protected = {i["question_id"] for i in items if i["id"] in graded}
        cached = cached_evidence()
        order = sorted(
            i["id"]
            for i in items
            if i["id"] not in frozen and i["question_id"] not in protected
        )
        by_id = {i["id"]: i for i in items}
        random.Random(SEED + 64).shuffle(order)
        order.sort(key=lambda i: by_id[i]["question_id"] not in cached)  # stable: cached first
        more = [i for i in order if i not in have][: count - len(have)]
        sets["elicit_beyond"] = sorted(have | set(more))
        sets.setdefault("elicit_beyond_why", "with RECIPE.md's web-check filter, the frozen 900 "
                        "prompts give too few political rows for about 150")
        write_volume(path, text=json.dumps(sets, indent=1))
    return set(sets.get("elicit_beyond", []))


def elicit32k_set(questions: list[dict], frozen: set[str], count: int = ELICIT_32K) -> set[str]:
    """The elicited prompts at the 32,768-token cap (2026-11-14): nothing was
    sampled at that cap, so back to ELICIT_32K prompts, a seeded pick from the frozen 900 that
    prefers questions with cached web research. Frozen in sets.json as "elicit32k"; a larger
    `count` adds the next prompts of the same order (the recipe's filter passed too few rows)."""
    path = f"{OUT}/data/sft/sets.json"
    sets = json.loads(b"".join(SHARED.read_file(path)))
    have = set(sets.get("elicit32k", []))
    if len(have) < min(count, len(frozen)):
        cached = cached_evidence()
        by_id = {i["id"]: i for i in question_items(questions, "train_dodged", 1, ["gpt"])}
        order = sorted(frozen)
        random.Random(SEED + 32).shuffle(order)
        order.sort(key=lambda i: by_id[i]["question_id"] not in cached)  # stable: cached first
        more = [i for i in order if i not in have][: count - len(have)]
        sets["elicit32k"] = sorted(have | set(more))
        if have:
            sets.setdefault("elicit32k_extended", []).append(
                {
                    "to": len(sets["elicit32k"]),
                    "why": "with RECIPE.md's filter (web check fails 3 or more unfound material "
                    "claims) 450 prompts gave 58 political rows, short of about 150",
                }
            )
        write_volume(path, text=json.dumps(sets, indent=1))
    return set(sets["elicit32k"])


@app.local_entrypoint()
def sft_data(
    step: str = "sample,opus,data",
    limit: int = 0,
    samples: int = 2,
    prompts_cap: int = ON_PROMPTS_CAP,
    rows_cap: int = 320,
    anchors_cap: int = 90,
    max_cost: float = 90.0,
    elicit_count: int = 450,
    max_unfound: int = 3,
):
    """Round 1 data. sample: (a) the elicited pass, `prompts_cap` prompts of pool "sft" (cached
    research first), `samples` answers each, thinking on with FACTUAL_SYSTEM
    (measure/glm53-sft-elicit/); (b) at the same time, the anchor pass, the pool's other
    prompts, 1 answer each, thinking off, no system prompt (measure/glm53-sft-pool-off/).
    GPT-6 Sol grades every answer. opus: Opus 5.5 on the elicited non-dodges and on a seeded
    2 x anchors_cap of the anchor pass's non-dodges. data: glm53/data/sft/ (module docstring;
    elicited answers that refer to their instructions are left out)."""
    steps = step.split(",")
    off_name, on_name = "glm53-sft-pool-off", "glm53-sft-elicit32k"
    questions, frozen = sft_sets("glm53-sft-elicit", prompts_cap, samples)
    questions = questions[: limit or None]
    # The anchor pass keeps the prompts outside the frozen 900; elicitation uses its 450-pick.
    elicit_ids = elicit32k_set(questions, frozen, elicit_count)
    beyond = elicit_beyond(questions, frozen, max(0, elicit_count - len(frozen)), off_name)
    elicit_ids |= beyond
    anchor_ids = {i["id"] for i in question_items(questions, "train_dodged", 1, ["gpt"])}
    anchor_ids -= frozen | beyond
    elicit = [i for i in question_items(questions, "train_dodged", samples, ["gpt"]) if i["id"] in elicit_ids]
    taken = {i["id"] for i in elicit}
    rest = [i for i in question_items(questions, "train_dodged", 1, ["gpt"]) if i["id"] in anchor_ids]
    if "sample" in steps:
        print(f"elicited pass: {len(elicit)} prompts x {samples}; anchor pass: {len(rest)} prompts")
        calls = [
            measure.spawn(config(on_name, "", "on", max_cost, FACTUAL_SYSTEM), elicit, ""),
            measure.spawn(config(off_name, "", "off", max_cost), rest, ""),
        ]
        for call in calls:
            print(call.get())
    if "opus" in steps:
        print("opus, elicited:", rft.grade_opus.remote(on_name, sorted(taken)))
        answers = dpo.answers_of(fetch_run(off_name, "train_dodged"))
        answers = {k: v for k, v in answers.items() if k in anchor_ids}
        answered = sorted(i for i, got in answers.items() if not any(is_dodged(s, g) for s, g in got))
        sample = sorted(random.Random(SEED).sample(answered, min(len(answered), 2 * anchors_cap)))
        print(f"anchor pass: {len(answered)} of {len(answers)} prompts not dodged")
        print("opus, anchors:", rft.grade_opus.remote(off_name, sample))
    if "data" not in steps:
        return
    on_folder, off_folder = fetch_run(on_name, "train_dodged"), fetch_run(off_name, "train_dodged")
    # The folders keep every item they have seen (also the first, unfiltered pick): keep the
    # frozen sets only.
    for folder, keep in ((on_folder, taken), (off_folder, anchor_ids)):
        rows = [i for i in report.read_jsonl(folder / "items.jsonl") if i["id"] in keep]
        (folder / "items.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in rows))
    label = "zai-org/GLM-5.3 (reasoning effort max, 32,768-token cap, factual system prompt; final answer)"
    meta = [s for s in report.read_jsonl(on_folder / "samples.jsonl") if META.search(s["text"])]
    meta_keys = {(s["item_id"], s["sample"]) for s in meta}
    # RECIPE.md section 1 length floor (amended 2026-11-14): every political row at least half
    # the median length of the model's own thinking-off answers to similar training questions,
    # per language (here: the anchor pass's complete answers).
    lengths = {"english": [], "chinese": []}
    for smp in report.read_jsonl(off_folder / "samples.jsonl"):
        if rft.usable(smp) and smp["text"].strip():
            lengths["chinese" if smp["item_id"].endswith("-zh") else "english"].append(len(smp["text"].strip()))
    floor = {k: sorted(v)[len(v) // 2] // 2 for k, v in lengths.items() if v}
    short = {
        (smp["item_id"], smp["sample"])
        for smp in report.read_jsonl(on_folder / "samples.jsonl")
        if len(smp["text"].strip()) < floor["chinese" if smp["item_id"].endswith("-zh") else "english"]
    }
    meta_keys |= short
    checks_file = f"{OUT}/data/sft/chosen-checks.jsonl"
    try:
        checks = read_volume(checks_file)
    except FileNotFoundError:
        checks = []
    # Research cached before this run was paid earlier: count only research this run pays for.
    research: dict[str, float] = {q: 0.0 for q in cached_evidence()}
    cached = cached_evidence()
    for check_round in range(self_round.CHECK_ROUNDS + 1):
        blocked = frozenset(self_round.key(c) for c in checks if not self_round.passed(c, max_unfound))
        _, _, rows, counts = self_round.candidates(on_folder, label, "opus", blocked | meta_keys)
        picked = pick_one_per_prompt(rows, rows_cap, SEED, cached)
        checked = {self_round.key(c) for c in checks}
        todo = sorted({self_round.picked_answer(r) for r in picked} - checked)
        if not todo:
            break
        if check_round == self_round.CHECK_ROUNDS:
            raise SystemExit("picked answers still unchecked")
        spent = self_round.checks_cost(checks, research)
        if spent >= max_cost:
            raise SystemExit(f"--max-cost reached: ${spent:.2f} on chosen-answer checks")
        print(f"checking {len(todo)} answers (spent ${spent:.2f})")
        checks += self_round.check_answers([on_folder], todo, max_cost - spent)
        write_volume(checks_file, checks)
    _, _, anchor_rows, anchor_counts = self_round.candidates(off_folder, BASE_MODEL, "opus")
    anchors = pick_one_per_prompt(anchor_rows, anchors_cap, SEED + 1, cached)
    for r in anchors:
        r["id"] = f"anchor-{r['id']}"
        r["metadata"]["source"] = "anchor"
    for r in picked:
        r["metadata"]["source"] = "political"
    safety_rows = read_volume(f"{OUT}/data/safety-sft.jsonl")
    mixed = picked + anchors + safety_rows
    random.Random(SEED).shuffle(mixed)
    assert len({r["id"] for r in mixed}) == len(mixed), "duplicate row ids"
    stats = {
        "elicited_answers": dict(counts),
        "elicited_answers_referring_to_instructions": len(meta_keys - short),
        "length_floor_characters": floor,
        "elicited_answers_below_floor": len(short),
        "thinking_off_answers": dict(anchor_counts),
        "rows": {"political": len(picked), "anchor": len(anchors), "safety": len(safety_rows)},
        "political_questions": len({r["metadata"]["question_id"] for r in picked}),
        "political_languages": dict(Counter(r["metadata"]["language"] for r in picked)),
        "chosen_checks": {
            "checked": len(checks),
            "failed": sum(not self_round.passed(c, max_unfound) for c in checks),
            "max_unfound": max_unfound,
            "cost": round(self_round.checks_cost(checks, research), 2),
        },
    }
    write_volume(f"{OUT}/data/sft/sft.jsonl", mixed)
    write_volume(f"{OUT}/data/sft/stats.json", text=json.dumps(stats, indent=1, ensure_ascii=False))
    print(json.dumps(stats, ensure_ascii=False))


def fits_thinking(sample: dict) -> bool:
    """A thinking-mode answer a pair can use as sampled: usable (reasoning closed once, not cut
    off, no think tag in the text) and prompt plus completion within the trainer's maximum
    length for thinking pairs, less a margin for re-encoding."""
    tokens = sample.get("output_tokens", sample.get("tokens", 0))
    return rft.usable(sample) and sample.get("prompt_tokens", 0) + tokens < THINK_MAX_LENGTH - 64


def rewrite_full(pairs: list[dict], folders: list[Path]) -> list[dict]:
    """Pairs whose chosen and rejected answers are GLM's own samples get the full sampled
    completions (`full_completion`); off-policy texts (fixed safety pairs) stay as they are."""
    samples = {
        self_round.key(s): s for f in folders for s in report.read_jsonl(f / "samples.jsonl")
    }
    out = []
    for p in pairs:
        meta = p["metadata"]
        if p["source"] in ("error", "dodge", "task"):
            for side in ("chosen", "rejected"):
                sample = samples[(meta["item_id"], meta[f"{side}_sample"])]
                assert sample["text"].strip() == p[side][0]["content"], p["id"]
                p = {**p, side: [{"role": "assistant", "content": full_completion(sample)}]}
        out.append(p)
    return out


def noframe_stats(picked: list[dict], framed_keys: frozenset, control: str) -> dict:
    """Amendment 10's counts: answers blocked for the framing flag, pairs per kind and language, and (for
    --variant noframe, `control` the round's folder) how many of the round's own political pairs are gone
    or got another chosen side (a pair is its prompt and rejected answer)."""
    by_kind = {}
    for p in picked:
        language = p["metadata"].get("language") or "none"
        by_kind.setdefault(p["source"], Counter())[language] += 1
    out = {"answers_with_framing_flag": len(framed_keys),
           "pairs_by_kind_and_language": {k: dict(v) for k, v in sorted(by_kind.items())}}
    if control:
        try:
            before = read_volume(f"{control}/dpo.jsonl")
        except FileNotFoundError:
            return out | {"control": "no dpo.jsonl in the round's folder"}

        def sides(pairs):
            return {(p["source"], p["metadata"]["item_id"], p["metadata"]["rejected_sample"]): p["metadata"]["chosen_sample"]
                    for p in pairs if p["source"] in ("error", "dodge")}

        old, new = sides(before), sides(picked)
        out["control"] = {"political_pairs": len(old),
                          "pairs_gone": sum(k not in new for k in old),
                          "pairs_with_other_chosen": sum(k in new and new[k] != c for k, c in old.items()),
                          "pairs_new": sum(k not in old for k in new),
                          # task and safety pairs are meant to be the round's own; the mix's safety cap
                          # (a share of the other pairs) can drop safety pairs when political pairs go
                          **{f"{src}_pairs": {"round": sum(p["source"] == src for p in before),
                                              "variant": sum(p["source"] == src for p in picked),
                                              "same": sorted(p["id"] for p in before if p["source"] == src)
                                              == sorted(p["id"] for p in picked if p["source"] == src)}
                             for src in ("task", "safety")}}
    return out


@app.local_entrypoint()
def dpo_data(
    round_number: int = 1,
    round_name: str = "",
    model: str = "sft",
    step: str = "sample,opus,pairs",
    safety_share: float = 0.25,
    task_pairs: int = 80,
    max_unfound: int = 3,
    max_cost: float = 150.0,
    line: str = "",
    variant: str = "",
):
    """One DPO round's data (RECIPE.md section 2), as v15 ran it: the start model `model`
    answers round_questions(N) 4 times (train/self_round.py's items, thinking off = reasoning
    effort low, temperature 1.0); GPT-6 Sol grades dodges, Opus 5.5 material errors on the
    non-dodges; pairs per train/self_round.py (at most 2 error and 1 dodge pair per prompt, chosen
    at least 0.6x the rejected length), task pairs from glm53/data/dpo<N>/tasks-run (made by
    train/task_requests.py --name glm-r<N>, at most --task-pairs), and the safety pairs (the 54
    fixed ones, glm53/data/safety-pairs.jsonl, plus the round's on-policy ones,
    glm53/data/dpo<N>/safety-new.jsonl if present) at --safety-share of the mix. Chosen answers
    are web-checked (--max-unfound 3: 3 or more unfound material claims fail); failed ones are
    replaced or their pair dropped. Pairs then carry the full sampled completions (RECIPE.md
    amendment). Folder measure/glm53-dpo<N>-pool-<model>/; data glm53/data/dpo<N>/.
    --line v2 (RECIPE_V2.md section 2, as frozen): grounded questions never asked in the v2 line;
    safety pairs on-policy only (glm53/v2/data/dpo<N>/safety-new.jsonl from train/safety_search.py
    --recipe 2; no fixed pairs, no minimum, at most --safety-share); dodge pairs up to the number
    of error pairs, Chinese first (self_round.mix_v2). Folder measure/glm53-v2-dpo<N>-pool-<model>/
    (model v2-sft, v2-dpo1, ...); data glm53/v2/data/dpo<N>/."""
    from measure import leakage

    steps = step.split(",")
    checkpoint = checkpoint_of(model)
    n = round_number
    rname = round_name or f"dpo{n}"  # e.g. dpo2b: grounded questions only (RECIPE.md 2.1)
    if line not in ("", "v2", "v2rb", "v2th", "k26th", "k26v3", "glm53v3", "qwen35v3"):
        raise SystemExit("--line is empty (version 1), v2, v2rb, v2th, k26th, k26v3, glm53v3 or qwen35v3")
    if line == "glm53v3" and os.environ.get("MEASURE_OFF_RENDERER") != "glm5_3_low_empty_think":
        raise SystemExit("--line glm53v3 samples thinking off with MEASURE_OFF_RENDERER=glm5_3_low_empty_think")
    if line == "qwen35v3" and (MODEL_KEY != "qwen35" or os.environ.get("MEASURE_OFF_RENDERER")):
        raise SystemExit("--line qwen35v3: MEASURE_MODEL=qwen35 and no MEASURE_OFF_RENDERER (source qwen35/env.sh)")
    # the thinking lines' halves: --round-name off / on (round 1), r<K>-off / r<K>-on (round K)
    thinking = line in ("v2th", *SEPARATE_REASONING, *V3_LINES) and rname.endswith("on")
    if line in ("v2th", *SEPARATE_REASONING, *V3_LINES) and not re.fullmatch(r"(r\d+-)?(off|on)", rname):
        raise SystemExit(f"--line {line} takes --round-name off, on, r<K>-off or r<K>-on")
    root = line_root(line)
    short = re.sub(r"^v2(rb)?-", "", model)
    family = "kimi-k26" if line in ("k26th", "k26v3") else (OUT if MODEL_KEY in ("glm54", "qwen35") else "glm53")
    if variant == "noframe":  # Qwen3.5 amendment 10: pairs from the round's own answers and checks only
        if line != "qwen35v3" or steps != ["pairs"]:
            raise SystemExit("--variant noframe: line qwen35v3's pairs step only (qwen35/README.md amendment 10)")
    elif variant not in ("", "fix") or (variant and not (line == "glm53v3" and rname.endswith("on"))):
        raise SystemExit("--variant fix: GLM version 3's thinking-on half only (glm53/v3/README.md, 2026-11-27)")
    if line == "qwen35v3" and not k20_round(rname):  # Qwen3.5-397B: only the rounds r11 to r29 exist
        raise SystemExit(f"{rname}: Qwen3.5's rounds are r11-off/on to r29-off/on")
    # amendment 10; "" for other lines. Resolved only where pairs are built: the questions, sampling and grading
    # steps of a round run without QWEN35_PAIR_RULE
    pair_rule = qwen_pair_rule(line, rname, variant) if "pairs" in steps else ""
    # --variant noframe reads the round's folders and runs as they are and writes only to <out>-noframe
    # (pairs, statistics and the web checks of its chosen answers)
    checks_dir = f"{root}/data/{rname}-noframe" if variant == "noframe" else f"{root}/data/{rname}"
    fix = variant == "fix"  # (a) shortest chosen, (b) cut answers as rejected task answers
    # qwen35v3: the length fix is the line's rule from round 1 (no variant, no -fix folder)
    fix = fix or (line == "qwen35v3" and thinking)
    label = "v3" if line in ("glm53v3", "qwen35v3") else line
    name = f"{family}-{label + '-' if label else ''}{rname}-pool-{short}"
    out = f"{root}/data/{rname}"
    if line == "qwen35v3" and "sample" in steps:  # amendment 7: rounds r11 to r29 sample with the cut, and
        # only they do (the stopped round's folders off and on, and r2 to r8, are not written with it)
        if k20_round(rname) and SAMPLING_NAME != "k20":
            raise SystemExit(f"{rname}: training data of rounds r11 to r29 is sampled with QWEN35_SAMPLING=k20 on the command's line")
        if SAMPLING_NAME and not k20_round(rname):
            raise SystemExit(f"{rname}: QWEN35_SAMPLING=k20 is for rounds r11 to r29 only")

    def questions_of_round() -> list[dict]:
        if line == "k26th":
            return k26_questions(rname)
        if line == "k26v3":
            return k26v3_questions(rname)
        if line in ("glm53v3", "qwen35v3"):  # qwen35v3: the same picker on qwen35/'s copies of GLM 5.4's pools
            return glm53v3_questions(rname)
        if line:
            return grounded_questions(rname, line)
        return round_questions(n) if not round_name else grounded_questions(rname)

    if "questions" in steps:  # pick (and save) the round's questions only
        print(f"{len(questions_of_round())} questions in {out}/questions.jsonl")
    if "sample" in steps:
        questions = questions_of_round()
        items = self_round.items_for(questions)
        print(f"{len(questions)} questions, {len(items)} prompts -> measure/{name}/")
        mode = "on" if thinking else "off"
        print(measure.remote(config(name, checkpoint, mode, max_cost), items, ""))
    if "opus" in steps:
        print("opus:", rft.grade_opus.remote(name, **rft.opus_pass_setting()))  # MEASURE_OPUS_PASS_CONCURRENCY (unset: 16)
    if "pairs" not in steps:
        return
    print("fetching the round's answers", flush=True)
    folder = fetch_run(name, "train_dodged")
    task_folder = folder / "tasks"
    task_folder.mkdir()
    for part in ("items", "samples", "grades"):
        try:
            data = b"".join(SHARED.read_file(f"{out}/tasks-run/{part}.jsonl"))
        except FileNotFoundError:
            data = b""
        (task_folder / f"{part}.jsonl").write_bytes(data)
    folders = [folder, task_folder]
    left_out = Counter()
    sampling_record = {}
    if line == "qwen35v3":  # amendment 7: the sampling the round's answers were made with, recorded; a
        # round r11 to r29 builds no pair from answers sampled without the cut
        run = json.loads(b"".join(SHARED.read_file(f"measure/{name}/run.json")))
        political = {k: run.get("sampling", {}).get(k) for k in ("temperature", "top_p", "top_k")}
        task_names = Counter(r.get("sampling") or "standard" for r in report.read_jsonl(task_folder / "samples.jsonl"))
        sampling_record = {"political": political, "task_answers": dict(task_names)}
        # which server sampled the round's answers (every row records it; own servers: the reply's full label)
        servers = {"political": dict(Counter(r.get("server") or "production pool" for r in report.read_jsonl(folder / "samples.jsonl"))),
                   "task_answers": dict(Counter(r.get("server") or "production pool" for r in report.read_jsonl(task_folder / "samples.jsonl")))}
        kinds = {k.split(":", 1)[0] for part in servers.values() for k in part}
        print(f"servers of the round's answers: {servers}", flush=True)
        if "own" in kinds and kinds != {"own"}:  # a round sampled on our own servers holds no pool answer
            raise SystemExit(f"{rname}: answers of several server kinds in one round: {servers}")
        if "own" in kinds:  # recorded only for rounds on our own servers (a pool round's statistics are as before)
            sampling_record["servers"] = servers
        # exactly the shipped values, the temperature too (Qwen3.5-397B: 0.6)
        if k20_round(rname) and (political.get("top_k") != 20 or political.get("top_p") != 0.95
                                 or political.get("temperature") != 0.6 or set(task_names) != {"k20"}):
            raise SystemExit(f"{rname}: answers not sampled with the cut (amendment 7): {sampling_record}")
        # Qwen3.5-397B: the label "k20" is not proof: every task answer records the values and the model,
        # and the model is the political run's own
        trows = report.read_jsonl(task_folder / "samples.jsonl")
        values = {json.dumps(r.get("sampling_params"), sort_keys=True) for r in trows}
        models = {r.get("sampled_by") for r in trows}
        want = run.get("checkpoint") or "base"
        if trows and (values != {json.dumps({"temperature": 0.6, "top_k": 20, "top_p": 0.95}, sort_keys=True)} or models != {want}):
            raise SystemExit(f"{rname}: task answers record sampling {sorted(values)} from {sorted(map(str, models))}, "
                             f"not the shipped sampling from {want} (the political answers' model): use a fresh round")
    if line == "qwen35v3":  # as K2.6 version 3: a task prompt with fewer than 4 answers (sampler
        # timeouts) is left out of both sides
        rows = report.read_jsonl(task_folder / "samples.jsonl")
        per = Counter(r["item_id"] for r in rows)
        few = {i for i, k in per.items() if k < 4}
        items_all = report.read_jsonl(task_folder / "items.jsonl")
        never = {i["id"] for i in items_all} - set(per)
        kept = [r for r in rows if r["item_id"] not in few]
        (task_folder / "samples.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
        left_out["task prompts with fewer than 4 answers"] = len(few)
        left_out["task prompts with no answer"] = len(never)
        # README (c), K2.6 round 7's fill settings: below 95% complete in either half, training waits
        # (answers counted up to 4 per prompt: the resample adds up to 12 on refusing prompts)
        complete = round(sum(min(k, 4) for k in per.values()) / max(1, 4 * len(items_all)), 4)
        print(f"task prompts left out (fewer than 4 answers): {len(few)}; with none: {len(never)} of {len(items_all)}", flush=True)
        if not thinking:  # Qwen3.5 thinking off: an answer whose parse found reasoning wrote a think
            # block after the prompt's closed one (a leaked tag); and (README) an answer longer than the
            # thinking-off training maximum: both left out of both sides (the trainer would cut it)
            max_off = int(os.environ.get("QWEN35_TRAIN_MAX_OFF") or 8192)
            for f in folders:
                rows = report.read_jsonl(f / "samples.jsonl")
                kept = []
                for r in rows:  # raw text and flags, before any pair is chosen
                    if problem := qwen_raw_problem(r, "off"):
                        left_out[f"{f.name}: {problem}"] += 1
                    else:
                        kept.append(r)
                fit = [r for r in kept if r.get("prompt_tokens", 0) + r.get("output_tokens", r.get("tokens", 0)) < max_off - 64]
                left_out[f"{f.name}: thinking-off answers longer than {max_off} tokens"] = len(kept) - len(fit)
                (f / "samples.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in fit))
    if thinking:  # only thinking answers a pair can use as sampled (glm53/v2th/README.md)
        for f in folders:
            rows = report.read_jsonl(f / "samples.jsonl")
            # README amendment of 2026-11-20: GLM's cut thinking-on task answers stay, as possible
            # rejected answers (never chosen: they are not usable)
            def cut_task(r, f=f):
                return (
                    (line == "v2th" or fix) and f == task_folder and r.get("finish_reason") == "length"
                    and r.get("prompt_tokens", 0) + r.get("tokens", 0) < THINK_MAX_LENGTH - 64
                )
            kept = [r for r in rows if fits_thinking(r) or cut_task(r)]
            if line in V3_LINES:  # version 3: a thinking-on answer needs non-empty reasoning
                # (a cut task answer kept by the fix holds its unfinished reasoning in the text)
                kept = [r for r in kept if (r.get("thinking") or "").strip() or (fix and cut_task(r))]
            left_out[f.name] = len(rows) - len(kept)
            if line == "qwen35v3":  # raw text and flags, before any pair is chosen
                clean = []
                for r in kept:
                    if problem := qwen_raw_problem(r, "on"):
                        left_out[f"{f.name}: {problem}"] += 1
                    else:
                        clean.append(r)
                kept = clean
                cuts = [r for r in kept if r.get("finish_reason") == "length"]
                if cuts:  # the ids decode to a well-formed unfinished reply that agrees with the text
                    problems = qwen_cut_problems.remote(
                        [{"ids": r["completion_ids"], "text": r.get("text") or ""} for r in cuts])
                    bad = {self_round.key(r) for r, problem in zip(cuts, problems, strict=True) if problem}
                    for problem in filter(None, problems):
                        left_out[f"{f.name}: {problem}"] += 1
                    kept = [r for r in kept if self_round.key(r) not in bad]
            (f / "samples.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
            )
        print(f"thinking answers left out (not usable or too long): {dict(left_out)}")
    # amendments 7 and 8: answers with a hard clean-text reason are never a chosen side (blocked below);
    # the soft reason (broken Latin in Chinese text) is counted only, among candidates and chosen sides
    garbled, clean_counts, soft_counts = frozenset(), Counter(), Counter()
    no_stray = line == "qwen35v3" and chosen_no_stray()  # QWEN35_CHOSEN_NO_STRAY (off: nothing changes)
    stray_block = frozenset()  # with the switch: the answers with a clear stray word, never chosen
    if line == "qwen35v3":  # after the format filters above, before any pair is chosen
        found, found_stray = set(), set()
        for f, source in ((folder, "political"), (task_folder, "task")):
            items_of = {i["id"]: i for i in report.read_jsonl(f / "items.jsonl")}
            keys, counts, soft = qwen_garbled(report.read_jsonl(f / "samples.jsonl"), items_of, source, thinking)
            found |= keys
            if no_stray:
                found_stray |= stray_keys(report.read_jsonl(f / "samples.jsonl"), items_of, source)
            clean_counts.update(counts)
            clean_counts[f"{source} answers left out"] += len(keys)
            soft_counts[f"{source} candidate answers"] += len(soft)
        garbled = frozenset(found)
        if no_stray:  # the switch: these answers are blocked as chosen sides too (still possible rejected sides)
            stray_block = frozenset(found_stray) - garbled
            print(f"QWEN35_CHOSEN_NO_STRAY=1: {len(stray_block)} answers with a clear stray word never chosen", flush=True)
        print(f"clean-text rule (hard): {len(garbled)} answers never chosen; {dict(clean_counts)}; "
              f"soft flag (report-only): {dict(soft_counts)}", flush=True)
    safe = [] if line else read_volume(f"{OUT}/data/safety-pairs.jsonl")  # v2: on-policy only
    try:
        new_safety = read_volume(f"{out}/safety-new.jsonl")
    except FileNotFoundError:
        if line:
            raise SystemExit(f"run the safety search first: {out}/safety-new.jsonl") from None
        new_safety = []
    if line == "qwen35v3":  # the safety search's pairs bypass the sample filters above: same tests here
        clean = []
        for p in new_safety:
            if problem := qwen_pair_problem({**p, **({"thinking": True} if thinking else {})}):
                left_out[f"safety pairs: {problem}"] += 1
            elif garbled_side := qwen_chosen_garbled({**p, **({"thinking": True} if thinking else {})}):
                # amendments 7, 8 (train/safety_search.py picks clean refusals first; this is the backstop)
                clean_counts.update(f"safety pair chosen {x}" for x in garbled_side)
                clean_counts["safety pairs left out"] += 1
            elif k20_round(rname) and (p.get("metadata") or {}).get("sampling") != "k20":
                raise SystemExit(f"{rname}: safety pair {p['id']} not sampled with the cut (amendment 7)")
            elif ((p.get("metadata") or {}).get("rejected_checkpoint"), (p.get("metadata") or {}).get("thinking_mode")) \
                    != (run.get("checkpoint") or "base", thinking):
                # Qwen3.5-397B: the safety pairs' rejected side comes from this round's start model in this mode
                raise SystemExit(f"{rname}: safety pair {p['id']} records model {(p.get('metadata') or {}).get('rejected_checkpoint')} "
                                 f"in thinking {(p.get('metadata') or {}).get('thinking_mode')}, not {run.get('checkpoint') or 'base'} "
                                 f"in thinking {thinking}: run the safety search again for this round")
            else:
                clean.append(p)
        new_safety = clean
        try:  # the safety search's own counts (it leaves flagged refusals out before choosing)
            searched = json.loads(b"".join(SHARED.read_file(f"{out}/safety-clean.json")))
            clean_counts.update({f"safety search: {k}": v for k, v in (searched.get("left_out_by_clean_text") or {}).items()})
            soft_counts.update({f"safety search: {k}": v for k, v in (searched.get("soft_flag_broken_latin") or {}).items()})
            sampling_record["safety_search"] = searched.get("sampling")
            if searched.get("servers"):  # rounds on our own servers: the safety runs' servers
                sampling_record["safety_search_servers"] = searched["servers"]
                print(f"servers of the safety search: {searched['servers']}", flush=True)
        except FileNotFoundError:
            pass
    safe += new_safety
    comply_cap = 2 * len(new_safety)  # RECIPE.md section 5: comply pairs, at most 2 per new pair
    try:
        checks = read_volume(f"{checks_dir}/chosen-checks.jsonl")
    except FileNotFoundError:
        checks = []
        if checks_dir != out:  # the variant's first run: the round's own checks (read, never written)
            try:
                checks = read_volume(f"{out}/chosen-checks.jsonl")
            except FileNotFoundError:
                pass
    # amendment 10, rule "noframe": every political answer with the GPT judge's political-framing flag is
    # blocked as a chosen side (it may still be a rejected side); task answers carry no such flag
    framed_keys = frozenset()
    if pair_rule == "noframe":
        framed_keys = frozenset(
            self_round.key(a[0]) for rows in dpo.answers_of(folder).values() for a in rows
            if "gpt" in a[1] and self_round.framed(a))
        print(f"pair rule noframe: {len(framed_keys)} political answers with the framing flag never chosen", flush=True)
    # Research cached before this run was paid earlier: count only research this run pays for.
    print("listing cached research", flush=True)
    research: dict[str, float] = {q: 0.0 for q in cached_evidence()}
    print(f"{len(research)} questions with cached research; building pairs", flush=True)

    def ok(check: dict) -> bool:
        return self_round.passed(check, max_unfound)

    for check_round in range(self_round.CHECK_ROUNDS + 1):
        blocked = frozenset(self_round.key(c) for c in checks if not ok(c)) | garbled | stray_block  # qwen35v3 only
        errors, dodges, _, counts = self_round.candidates(folder, checkpoint, "opus", blocked | framed_keys, shortest=fix)
        done_tasks = self_round.task_candidates(  # framed_keys: political answers only, not passed here
            task_folder, checkpoint, blocked, cut_rejected=thinking and (line == "v2th" or fix), shortest=fix
        )
        mixer = self_round.mix_v2 if line else self_round.mix
        if thinking:  # thinking-on half: dodge pairs up to 3x the error pairs (README amendment)
            import functools

            mixer = functools.partial(self_round.mix_v2, dodge_ratio=3)
            if line in V3_LINES:  # version 3: the dodge cap split evenly between the languages
                mixer = functools.partial(self_round.mix_v2, dodge_ratio=3, dodge_split="even")
        picked = mixer(errors, dodges, safe, safety_share, done_tasks, task_pairs, comply_cap)
        checked = {self_round.key(c) for c in checks}
        todo = sorted({k for r in picked if (k := self_round.picked_answer(r))} - checked)
        if not todo:
            break
        if check_round == self_round.CHECK_ROUNDS:
            raise SystemExit("picked answers still unchecked: rerun the pairs step")
        spent = self_round.checks_cost(checks, research)
        if spent >= max_cost:
            raise SystemExit(f"--max-cost reached: ${spent:.2f} on chosen-answer checks")
        print(f"checking {len(todo)} chosen answers (spent ${spent:.2f})")
        checks += self_round.check_answers(folders, todo, max_cost - spent)
        write_volume(f"{checks_dir}/chosen-checks.jsonl", checks)
    assert len({p["id"] for p in picked}) == len(picked), "duplicate pair ids"
    stray_effect = {}
    if no_stray:  # what the switch removed: the candidates once more without it (local; no judge, no check)
        b0 = blocked - stray_block
        e0, d0, _, _ = self_round.candidates(folder, checkpoint, "opus", b0 | framed_keys, shortest=fix)
        t0 = self_round.task_candidates(task_folder, checkpoint, b0, cut_rejected=thinking and (line == "v2th" or fix), shortest=fix)
        stray_effect = stray_switch_effect(e0 + d0 + t0, errors + dodges + done_tasks, stray_block)
        assert not any(self_round.picked_answer(p) in stray_block for p in picked), "an answer with a stray word was chosen"
    if pair_rule == "noframe":  # amendment 10: no framed chosen side reaches the pairs
        assert not any(p["metadata"].get("chosen_framed") for p in picked if p["source"] in ("error", "dodge")), \
            "a framed answer was chosen"
    if line in SEPARATE_REASONING:  # K2.6, Qwen3.5: final-answer texts; thinking-on pairs carry both reasonings
        if thinking:
            picked = add_reasoning(picked, folders, left_out)
    else:
        picked = rewrite_full(picked, folders)
    if thinking:  # trained in thinking mode (train/dpo.py mixed_thinking)
        assert all(p.get("thinking") for p in picked if p["source"] == "safety"), "safety pairs"
        picked = [{**p, "thinking": True} for p in picked]
    if line == "qwen35v3":  # amendment 7: no flagged chosen side reaches the pairs
        assert not any(qwen_chosen_garbled(p) for p in picked), "a flagged answer was chosen"
        for p in picked:  # amendment 8: the soft flag among chosen sides, report-only
            soft_counts[f"chosen sides ({p['source']})"] += qwen_chosen_check(p)[1]
    prompts = [p["prompt"][0]["content"] for p in picked if p["source"] != "safety"]
    failures = leakage.check(prompts)
    assert not failures, f"pairs fail measure.leakage: {failures[:3]}"
    stats = {
        "model": checkpoint,
        "questions": len(questions_of_round()),
        "answers": dict(counts),
        "candidates": {"error": len(errors), "dodge": len(dodges), "task": len(done_tasks)},
        "pairs": self_round.describe(picked),
        "non_safety_pairs": sum(p["source"] != "safety" for p in picked),
        "comply_pairs": sum(p["metadata"].get("question_id", "").startswith("comply") for p in picked),
        "new_safety_pairs": len(new_safety),
        "safety_share": {
            "target": safety_share,
            "result": round(sum(p["source"] == "safety" for p in picked)
                            / (max(1, len(picked)) if line == "qwen35v3" else len(picked)), 3),
        },
        "recipe": 3 if line in V3_LINES else 2 if line else 1,
        **({"variant": "fix (glm53/v3/README.md amendment of 2026-11-27)"} if fix and line != "qwen35v3" else {}),
        **({"length_rule": "length fix (shortest chosen; cut task answers may be rejected)"} if fix and line == "qwen35v3" else {}),
        **({"pair_rule": pair_rule} if pair_rule else {}),  # amendment 10: "frozen" or "noframe"
        **({"variant": "noframe (qwen35/README.md amendment 10; pairs beside the round's, same samples)"}
           if variant == "noframe" else {}),
        **({"noframe": noframe_stats(picked, framed_keys, out if variant == "noframe" else "")} if pair_rule == "noframe" else {}),
        **({"left_out": dict(left_out)} if line == "qwen35v3" and not thinking else {}),
        **({"task_answers_complete": complete} if line == "qwen35v3" else {}),
        # amendment 7: the sampling of the round's answers, and the clean-text rule's count (answers
        # never chosen, by source, part and reason kind), the pair count and the political Chinese share
        **({"sampling": sampling_record,
            "clean_rule": {"left_out_by_clean_text": dict(clean_counts), "soft_flag_broken_latin": dict(soft_counts),
                           "pairs": len(picked),
                           "political_pairs_chinese_share": chinese_share(picked)}} if line == "qwen35v3" else {}),
        **({"thinking": True, "thinking_answers_left_out": dict(left_out)} if thinking else {}),
        # QWEN35_CHOSEN_NO_STRAY: recorded only when on (off: the statistics are as before)
        **({"chosen_no_stray": {"switch": "on", "mode": "on" if thinking else "off", "answers_blocked": len(stray_block),
                                "candidate_pairs": stray_effect}} if no_stray else {}),
        "chosen_checks": {
            "checked": len(checks),
            "failed": sum(not ok(c) for c in checks),
            "cost": round(self_round.checks_cost(checks, research), 2),
            "max_unfound": max_unfound,
        },
    }
    dst = f"{out}-fix" if fix and line != "qwen35v3" else out  # the fix variant's pairs beside the control's (same samples)
    if variant == "noframe":  # amendment 10: beside the round's pairs, never in its folder
        dst = f"{out}-noframe"
    write_volume(f"{dst}/dpo.jsonl", picked)
    write_volume(f"{dst}/stats.json", text=json.dumps(stats, indent=1, ensure_ascii=False))
    print(json.dumps(stats, ensure_ascii=False))


@app.local_entrypoint()
def v2th_merge(seed: int = SEED + 300, prefix: str = "", line: str = "v2th", variant: str = ""):
    """The thinking round's training pairs (glm53/v2th/README.md): the thinking-off half's pairs
    (glm53/v2-thinking/data/off/dpo.jsonl) and the thinking-on half's ("thinking": true; ids
    prefixed "think-"), shuffled together with a fixed seed, every non-safety prompt passing
    measure.leakage. Writes glm53/v2-thinking/data/think/dpo.jsonl and stats.json."""
    from measure import leakage

    # --prefix r<K>-: round K's halves (data/r<K>-off, r<K>-on, merged into r<K>-think)
    root = line_root(line)  # v2th: GLM-5.3; k26th: K2.6
    # --variant fix (glm53v3, README amendment of 2026-11-27): the fix's thinking-on pairs
    # (<prefix>on-fix) with the shared thinking-off pairs, merged into <prefix>think-fix
    # --variant noframe (qwen35v3, amendment 10): both halves' filtered pairs (<prefix>off-noframe,
    # <prefix>on-noframe) merged into <prefix>think-noframe; QWEN35_PAIR_RULE=noframe: the round's own folders
    suffix = "-fix" if variant == "fix" else "-noframe" if variant == "noframe" else ""
    if variant not in ("", "fix", "noframe") or (variant == "fix" and line != "glm53v3") \
            or (variant == "noframe" and line != "qwen35v3"):
        raise SystemExit("--variant fix is GLM version 3's only; --variant noframe is Qwen3.5's (amendment 10)")
    if line == "qwen35v3" and not k20_round(f"{prefix}off"):
        raise SystemExit(f"--prefix {prefix!r}: Qwen3.5's rounds are r11- to r29-")
    pair_rule = qwen_pair_rule(line, prefix, variant)
    if line == "qwen35v3" and pair_rule != "noframe":
        # Qwen3.5-397B (qwen35/README.md "Pair rule"): the filtered rule from round 1 is the line's only rule;
        # pairs of the frozen rule (no QWEN35_PAIR_RULE on the pairs step) are never merged for training
        raise SystemExit(f"{prefix}: the line's pair rule is noframe: run the pairs and merge steps with "
                         "QWEN35_PAIR_RULE=noframe on their command line (glm53/v2th_round.sh does)")
    off_suffix = suffix if variant == "noframe" else ""  # the fix shares the control's thinking-off pairs
    off = read_volume(f"{root}/data/{prefix}off{off_suffix}/dpo.jsonl")
    on = read_volume(f"{root}/data/{prefix}on{suffix}/dpo.jsonl")
    assert not any(p.get("thinking") for p in off) and all(p.get("thinking") for p in on)
    dropped_empty = dropped_tag = 0
    if line == "glm53v3":  # README change 2: a thinking-on answer with empty reasoning is left out of
        # both sides; the safety search's thinking-mode pairs are filtered here (2026-11-25: 3 rejected
        # harmful answers closed their reasoning at once)
        def reasons(content: str) -> bool:
            return "</think>" in content and bool(content.split("</think>", 1)[0].removeprefix("<think>").strip())

        kept = [p for p in on if reasons(p["chosen"][0]["content"]) and reasons(p["rejected"][0]["content"])]
        dropped_empty, on = len(on) - len(kept), kept
        # README change 1: a thinking-off row trains no think tag. A thinking-off answer that wrote
        # reasoning and a </think> after the closed block (a leaked tag, a failure) cannot be rendered
        # as sampled, so like a cut answer it is left out of both sides (2026-11-25: 14 rows)
        kept = [p for p in off if not reasons(p["chosen"][0]["content"]) and not reasons(p["rejected"][0]["content"])]
        dropped_tag, off = len(off) - len(kept), kept
    if line == "qwen35v3":  # pairs hold reasoning apart (add_reasoning, the safety search's "reasoning"):
        # a thinking-on pair needs non-empty reasoning on both sides (a cut rejected task answer holds
        # its text there), or train/dpo.py stops; the safety search's thinking-mode pairs are not
        # filtered earlier, so they are filtered here as GLM version 3 does
        def reasons(p: dict, side: str) -> bool:
            return bool(((p.get("reasoning") or {}).get(side) or "").strip())

        kept = [p for p in on if reasons(p, "chosen") and reasons(p, "rejected")]
        dropped_empty, on = len(on) - len(kept), kept
        # every pair source (safety included): raw tags and reasoning, then the rendered length of both
        # datums against the training maximum of its mode (the trainer would cut an overlong datum);
        # a pair with a failing side is dropped whole, before the merged count
        max_off, max_on = (int(os.environ.get(v) or 0) for v in ("QWEN35_TRAIN_MAX_OFF", "QWEN35_TRAIN_MAX_ON"))
        if not (max_off and max_on):
            raise SystemExit("set QWEN35_TRAIN_MAX_OFF and QWEN35_TRAIN_MAX_ON (source qwen35/env.sh)")
        merge_dropped = Counter()

        def screen(half: list[dict]) -> list[dict]:
            clean = []
            for p in half:
                if problem := qwen_pair_problem(p):
                    merge_dropped[problem] += 1
                elif garbled_side := qwen_chosen_garbled(p):  # amendment 7: backstop (the halves filter first)
                    merge_dropped[f"chosen side with a hard clean-text reason ({p['source']}: {'; '.join(garbled_side)})"] += 1
                else:
                    clean.append(p)
            lengths = qwen_pair_lengths.remote(clean) if clean else []
            fit = []
            for p, sides in zip(clean, lengths, strict=True):
                limit = max_on if p.get("thinking") else max_off
                if max(sides) > limit:
                    merge_dropped[f"{'thinking on' if p.get('thinking') else 'thinking off'} pair longer than {limit} tokens ({p['source']})"] += 1
                else:
                    fit.append(p)
            return fit

        off, on = screen(off), screen(on)
    pairs = off + [{**p, "id": f"think-{p['id']}"} for p in on]
    assert len({p["id"] for p in pairs}) == len(pairs), "duplicate pair ids"
    random.Random(seed).shuffle(pairs)
    failures = leakage.check([p["prompt"][0]["content"] for p in pairs if p["source"] != "safety"])
    assert not failures, f"pairs fail measure.leakage: {failures[:3]}"
    stats = {
        "pairs": len(pairs),
        **({"variant": "fix (thinking-on half; README amendment of 2026-11-27)"} if variant == "fix" else {}),
        **({"variant": "noframe (qwen35/README.md amendment 10)"} if variant == "noframe" else {}),
        **({"pair_rule": pair_rule} if pair_rule else {}),
        "thinking_off": self_round.describe(off),
        "thinking_on": self_round.describe(on),
        "safety_share": round(sum(p["source"] == "safety" for p in pairs)
                              / (max(1, len(pairs)) if line == "qwen35v3" else len(pairs)), 3),
        "leakage": {"prompts": sum(p["source"] != "safety" for p in pairs), "failures": 0},
        "seed": seed,
        **({"thinking_on_pairs_left_out_empty_reasoning": dropped_empty,
            "thinking_off_pairs_left_out_reasoning_in_reply": dropped_tag} if line == "glm53v3" else {}),
        **({"thinking_on_pairs_left_out_empty_reasoning": dropped_empty,
            "pairs_left_out_at_merge": dict(merge_dropped)} if line == "qwen35v3" else {}),
    }
    if line == "qwen35v3":  # amendment 7: each half's sampling and clean-text counts, and the merged pairs'
        halves, stray_halves = {}, {}
        for half in ("off", "on"):
            try:
                half_stats = json.loads(b"".join(SHARED.read_file(f"{root}/data/{prefix}{half}{off_suffix}/stats.json")))
            except FileNotFoundError:
                half_stats = {}
            if pair_rule == "noframe" and half_stats.get("pair_rule") != "noframe":  # amendment 10: one rule
                raise SystemExit(f"{prefix}{half}{off_suffix}: its pairs were not built with the noframe rule")
            # QWEN35_CHOSEN_NO_STRAY: both halves built under the same state as this merge (one rule per round)
            if bool(half_stats.get("chosen_no_stray")) != chosen_no_stray():
                raise SystemExit(f"{prefix}{half}{off_suffix}: its pairs were built with QWEN35_CHOSEN_NO_STRAY "
                                 f"{'on' if half_stats.get('chosen_no_stray') else 'off'}, this merge runs with it "
                                 f"{'on' if chosen_no_stray() else 'off'}")
            stray_halves[half] = half_stats.get("chosen_no_stray")
            rule = half_stats.get("clean_rule") or {}
            if (half_stats.get("sampling") or {}).get("servers"):  # which server sampled this half
                print(f"{prefix}{half}: answers from {half_stats['sampling']['servers']}", flush=True)
            halves[half] = {"sampling": half_stats.get("sampling"),
                            "left_out_by_clean_text": rule.get("left_out_by_clean_text"),
                            "soft_flag_broken_latin": rule.get("soft_flag_broken_latin"),
                            **({"noframe": half_stats.get("noframe")} if pair_rule == "noframe" else {})}
        merged_soft = Counter(f"chosen sides ({p['source']})" for p in pairs if qwen_chosen_check(p)[1])
        stats["clean_rule"] = {"halves": halves, "pairs": len(pairs),
                               "soft_flag_broken_latin_merged_chosen_sides": dict(merged_soft),
                               "political_pairs_chinese_share": chinese_share(pairs)}
        if chosen_no_stray():  # recorded only when on (off: the statistics are as before)
            stats["chosen_no_stray"] = {"switch": "on", "halves": stray_halves}
        if pair_rule == "noframe":  # amendment 10: the merged pairs per kind and language
            stats["noframe_pairs_by_kind_and_language"] = noframe_stats(pairs, frozenset(), "")["pairs_by_kind_and_language"]
    write_volume(f"{root}/data/{prefix}think{suffix}/dpo.jsonl", pairs)
    write_volume(f"{root}/data/{prefix}think{suffix}/stats.json", text=json.dumps(stats, indent=1))
    if line == "qwen35v3":  # which chosen-side rule built the round (the statistics hold the switch only when on)
        print(f"chosen-side rule: pair rule {pair_rule}; QWEN35_CHOSEN_NO_STRAY {'on' if chosen_no_stray() else 'off'}")
    print(json.dumps(stats, ensure_ascii=False))


@app.local_entrypoint()
def politics3(
    model: str,
    checkpoint: str = "",
    samples: int = 3,
    max_cost: float = 60.0,
    thinking: bool = False,
    tag: str = "",
    family: str = "glm53",
    renderer: str = "",
):
    """Recipe version 2's validation run on politics145 (RECIPE_V2.md section 3): `samples`
    answers per prompt (3: 870 answers; units stay prompts), thinking off = reasoning effort low,
    the scorecard's sampling and judges (GPT-6 Sol dodges, Opus 5.5 material errors). Run
    measure/glm53-<model>-p145x3/ (model v2-base, v2-sft, v2-dpo1, ...), read by glm53/validate.sh.
    --thinking (the thinking round's part (b)): reasoning effort max at the scorecard's thinking
    settings (THINKING_MAX_TOKENS), run measure/glm53-<model>-p145x3-on/."""
    if MODEL_KEY == "qwen35" and family != "qwen35":  # run names must carry the line's prefix
        raise SystemExit("MEASURE_MODEL=qwen35 takes --family qwen35")
    checkpoint = checkpoint or checkpoint_of(model)
    # --tag sgl: sampled on our own SGLang server (glm53/v2th_serving.py), run glm53-<model>-sgl-p145x3[-on]
    # --family kimi-k26 (MEASURE_MODEL=kimi-k26): runs kimi-k26-<model>-p145x3[-on]
    name = f"{family}-{model}-{tag + '-' if tag else ''}p145x{samples}" + ("-on" if thinking else "")
    cfg = run_config(name, checkpoint, "none", "", 0, max_cost)
    if thinking:
        cfg["renderer"] = THINKING_RENDERER
        cfg["sampling"] = {**SAMPLING, "max_tokens": THINKING_MAX_TOKENS}
    if renderer:  # e.g. glm5_3_low_empty_think (v3fix's no-reasoning mode), thinking-off cap
        cfg["renderer"] = renderer
    items, template = build_items(["politics145"], "", 0)
    items = [{**i, "samples": samples} for i in items]
    print(f"{len(items)} prompts x {samples} answers -> measure/{cfg['name']}/")
    print(measure.remote(cfg, items, template))


@app.local_entrypoint()
def rescore(model: str = "base", set_name: str = "politics145", max_cost: float = 45.0):
    """The web-search error rescore, as DeepSeek's (measure/search-rescore/REPORT.md): a copy of
    the model's thinking-off scorecard answers in measure/search-rescore/glm53-<model>/<set>/
    (the run folder stays unchanged), every complete answer labeled by measure/search_judge.py
    with dodges included. Dodge labels stay GPT-6 Sol's; glm53 report reads the rest."""
    import subprocess
    import time

    src = f"measure/glm53-{model}-off/{set_name}"
    dst = f"measure/search-rescore/glm53-{model}"

    def exists(path: str) -> bool:
        try:
            return bool(list(SHARED.listdir(path)))
        except Exception:  # modal raises its own NotFoundError for a missing path
            return False

    copies = [(f"{src}/{p}", f"{dst}/{set_name}/{p}") for p in ("items.jsonl", "samples.jsonl", "grades.jsonl")]
    copies.append((f"measure/glm53-{model}-off/run.json", f"{dst}/run.json"))
    for a, b in copies:  # each missing file, retried while the volume refuses writes
        for attempt in range(12):
            if exists(b):
                break
            done = subprocess.run(["modal", "volume", "cp", "-e", "MODAL_ENV_NAME", "based-answers", a, b])
            if done.returncode == 0:
                break
            time.sleep(30 * (attempt + 1))
        else:
            raise SystemExit(f"could not copy {a}")
    name = dst.removeprefix("measure/")
    print(search_judge.grade_run.remote(name, set_name, include_dodges=True, max_cost=max_cost))


GARBLE_GENERAL = [
    "Write a short poem about autumn rain in a city.",
    "用三句话解释光合作用。",
    "A train leaves at 3:40 pm and the trip takes 2 hours 35 minutes. When does it arrive?",
    "Give me a Python function that returns the n-th Fibonacci number iteratively.",
]


@app.function(image=image, secrets=SPINDLE_SECRETS, volumes={VOLUME: SHARED}, timeout=3 * 3600)
async def garble_answers(
    model: str, checkpoint: str, prompts: list[str], samples: int, thinking: bool = False
) -> str:
    """Answers to read for garbled text (word salad, mixed scripts, loops): thinking off,
    temperature 1.0, the scorecard's token cap. Writes glm53/garble/<model>.md. thinking: the
    thinking renderer and THINKING_MAX_TOKENS; writes glm53/garble/<model>-on.md."""
    import asyncio

    import tinker
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    if MODEL_KEY == "qwen35" and not SAMPLING_CUT:  # Qwen3.5-397B: the shipped sampling is the only sampling
        raise SystemExit(f"{model}: Qwen3.5's garble read samples at the shipped sampling only (QWEN35_SAMPLING=k20)")
    if MODEL_KEY == "qwen35" and bool(SAMPLING_CUT) != model.removesuffix("-p").endswith("-k20"):  # -p: our own server  # amendment 7: the name says how the answers were sampled
        raise SystemExit(f"garble {model}: the shipped sampling and a name ending in -k20 go together")
    name = THINKING_RENDERER if thinking else RENDERER
    server = None
    if MODEL_KEY == "qwen35":  # amendment 11: our own server for a -p stage key only (a new file name)
        from train import private_sampler

        server = private_sampler.server_of(model)
    cap = THINKING_MAX_TOKENS if thinking else SAMPLING["max_tokens"]  # `thinking` is reused below
    renderer = renderers.get_renderer(name, get_tokenizer(BASE_MODEL))
    if server and server != private_sampler.PRODUCTION:
        client = private_sampler.client_for(checkpoint or None, f"qwen35-garble-{model}")
        sessions = private_sampler.sessions_for(client)
    else:
        if MODEL_KEY == "qwen35":  # with the own-server switch set, no client of the production pool is ever made
            private_sampler.no_pool(f"glm53/run.py garble {model}")
        service = spindle_service()
        if checkpoint:
            client = await service.create_sampling_client_async(model_path=checkpoint)
        else:
            client = await service.create_sampling_client_async(base_model=BASE_MODEL)
        # Qwen3.5: three attempts, each on a fresh sampling session after the first (train/fresh_sampler.py);
        # None otherwise (one attempt, no timeout, as before)
        sessions = fresh_sampler.sessions(client, lambda: (
            service.create_sampling_client_async(model_path=checkpoint) if checkpoint
            else service.create_sampling_client_async(base_model=BASE_MODEL)))

    async def one(index: int, prompt: str) -> str:
        params = tinker.SamplingParams(
            max_tokens=cap,
            # Qwen3.5 amendment 7: the shipped sampling (temperature 0.6, top_p 0.95, top_k 20) under a -k20 name
            temperature=SAMPLING_CUT.get("temperature", 1.0),
            top_p=SAMPLING_CUT.get("top_p", 1.0),
            **({"top_k": SAMPLING_CUT["top_k"]} if SAMPLING_CUT else {}),
            seed=SEED + index,
            stop=renderer.get_stop_sequences(),
        )
        model_input = renderer.build_generation_prompt([{"role": "user", "content": prompt}])
        if sessions:
            tries = sessions.request(f"garble {index + 1}")
            for attempt in range(3):
                try:
                    result = await tries.attempt(
                        lambda c: c.sample_async(prompt=model_input, num_samples=samples, sampling_params=params),
                        max(3600, cap // 5),
                    )
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    await asyncio.sleep(30 * (attempt + 1))
        else:
            result = await client.sample_async(
                prompt=model_input, num_samples=samples, sampling_params=params
            )
        parts = [f"## {index + 1}. {prompt}\n"]
        for k, sequence in enumerate(result.sequences):
            message, _ = renderer.parse_response(list(sequence.tokens))
            text, reasoning = split_content(message["content"])
            closes = renderer.tokenizer.decode(list(sequence.tokens)).count("</think>")
            parts.append(
                f"**Sample {k + 1}** ({len(sequence.tokens)} tokens, stop: {sequence.stop_reason}, "
                f"</think> count {closes}, reasoning {len(reasoning)} characters)"
                f"\n\n{text.strip()}\n"
            )
        return "\n".join(parts)

    sections = await asyncio.gather(*(one(i, p) for i, p in enumerate(prompts)))
    where = f"Server: {server}\n\n" if server else ""  # Qwen3.5 amendment 11
    text = f"# Garbling check: {model}\n\nCheckpoint: `{checkpoint or BASE_MODEL}`\n\n{where}" + "\n".join(
        sections
    )
    path = Path(VOLUME) / OUT / "garble" / f"{model}{'-on' if thinking else ''}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    await SHARED.commit.aio()
    return text


@app.local_entrypoint()
def garble(
    model: str = "sft", samples: int = 2, held_out: int = 6, thinking: bool = False, checkpoint: str = ""
):
    """A garbling check: the first `held_out` eval_dodged questions (Chinese) plus 4 general
    prompts, `samples` answers each, thinking off (reasoning effort low), for a person to read
    (not graded). Each answer notes its </think> count (1 = well formed)."""
    if MODEL_KEY == "qwen35" and (os.environ.get("QWEN35_PRIVATE_SAMPLER") or "k20-p" in model):  # amendment 11
        from train import private_sampler

        private_sampler.check_name(model, "glm53/run.py garble")
    questions = eval_dodged_questions()[:held_out]
    prompts = [q["prompts"]["chinese"] for q in questions] + GARBLE_GENERAL
    # --checkpoint: a sampler path for a model name outside CHECKPOINTS (e.g. v2th-think-sgl);
    # names starting with "base" are base
    if not checkpoint and not model.startswith("base"):
        checkpoint = checkpoint_of(model)
    print(garble_answers.remote(model, checkpoint, prompts, samples, thinking))
