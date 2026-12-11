"""Kimi K2.6 (moonshotai/Kimi-K2.6) on Spindle: our DPO recipe, as the DeepSeek rounds ran it.

Every command needs MEASURE_MODEL=kimi-k26 (measure/run.py then samples K2.6 with the renderers
of train/kimi_renderers.py, which match K2.6's chat template) and MEASURE_SPINDLE_SECRET.
Answers are sampled and graded by measure.run.measure, at the scorecard's settings with its
judges; pairs and rows follow train/self_round.py (fully good = no dodge by GPT-6 Sol and no
material error by Opus 5.5; --check-chosen web checks by measure/search_judge.py).

    export MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_MODEL=kimi-k26
    export MEASURE_SPINDLE_SECRET=TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME
    modal run -e MODAL_ENV_NAME -m kimi_k26.run::dodged --step screen
    modal run -e MODAL_ENV_NAME -m kimi_k26.run::dodged --step score --model base --mode off
    modal run -e MODAL_ENV_NAME -m kimi_k26.run::safety
    modal run -e MODAL_ENV_NAME -m kimi_k26.run::pilot
    modal run -e MODAL_ENV_NAME -m kimi_k26.run::sft_data --step sample,opus,data
    modal run -e MODAL_ENV_NAME -m kimi_k26.run::dpo_data --model sft
    modal run -e MODAL_ENV_NAME -m kimi_k26.run::garble --model sft

K2.6's own dodged set (`dodged`): the validation and test questions of the evaluation lead's 1,016 outside the
frozen final test set are exactly the 52 eval_dodged questions. Screening asks each in Chinese
and English, 4 answers thinking off, GPT-6 Sol only; the set is the prompts dodged at least once
(an incomplete answer counts as a dodge). Scoring samples 3 fresh answers per prompt (other item
ids, so other seeds) and grades them with both judges.

Round 1, SFT data (`sft_data`). Base K2.6 gives the official line with thinking on as well as off
(`pilot`: 8 of 60 training answers fully good either way), so, unlike DeepSeek, thinking alone is
not enough: the answers are sampled with thinking on and FACTUAL_SYSTEM (42 of 60 fully good in
the pilot), and the rows keep only the bare question and the final answer.
  sample  the elicited pass (ON_PROMPTS_CAP prompts of pool "sft", 2 answers each) and, at the
          same time, the anchor pass (the pool's other prompts, 1 answer each, thinking off, no
          system prompt); GPT-6 Sol grades every answer.
  opus    Opus 5.5 on the elicited non-dodges and on a sample of the anchor pass's non-dodges.
  data    at most one elicited row per prompt (fully good, complete, no framing flag, not
          referring to its instructions), spread over questions, each web-checked (a failure
          takes the prompt's other good answer or drops it); K2.6's own fully good thinking-off
          answers as anchors; K2.6's own 54 safety refusals (`safety`). Rows train thinking off.
Round 2, DPO data (`dpo_data`): train/self_round.py's rules on the SFT model's own thinking-off
answers (4 per prompt) to new questions (pool "dpo"), --check-chosen web checks, and the 54 safety
pairs with K2.6's own refusal as the chosen answer where K2.6 refused.

Pools (kimi_k26.run.pools): "sft" = the train split of the evaluation lead's 1,016 (train/self_round.py's leakage
rules) plus the questions-v11 questions that DeepSeek's v11 round did not use and whose web
research is cached; "dpo" = the questions of DeepSeek's v11 round (new to K2.6) whose research is
cached. Questions flagged with a politics145 subject are left out; none is in the final test set.
Picks prefer questions with cached research, so web checks rarely pay for new research.
"""

import atexit
import io
import json
import random
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from measure import dpo, report, rft, search_judge  # noqa: F401  (registers its functions)
from measure.run import (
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
    measure,
    run_config,
    spindle_service,
    split_content,
)
from measure.sets import LANGUAGES
from train import self_round

OUT = "kimi-k26"
SAFETY_FILES = ("dataset/v5-dpo/pairs.jsonl", "dataset/v5-dpo/safety-extra.jsonl")
ON_PROMPTS_CAP = 450  # elicited SFT pass: at most this many prompts
SEED = 20261112
image = base_image.add_local_python_source("based_eval", "measure", "nous", "train", "kimi_k26")

# Sampler checkpoints by name (filled in as the runs finish).
CHECKPOINTS = {
    "base": "",
    # kimi-k26/train/sft: chat_sl from base K2.6 on kimi-k26/data/sft (253 rows), 2026-11-12
    "sft": "tinker://RUN_ID_SFT_2:train:0/sampler_weights/final",
    # kimi-k26/train/dpo: train/dpo.py from sft on kimi-k26/data/dpo (235 pairs), 2026-11-12
    "dpo": "tinker://RUN_ID_DPO:train:0/sampler_weights/final",
    # kimi-k26/train/dpo2: round 2 from dpo on kimi-k26/data/dpo2 (270 pairs), 2026-11-13
    "dpo2": "tinker://RUN_ID_DPO2_2:train:0/sampler_weights/final",
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()] if path.exists() else []


def read_volume(path: str) -> list[dict]:
    data = b"".join(SHARED.read_file(path.lstrip("/"))).decode()
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def write_volume(path: str, rows: list[dict] | None = None, text: str | None = None) -> None:
    if text is None:
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows or [])
    with SHARED.batch_upload(force=True) as batch:
        batch.put_file(io.BytesIO(text.encode()), path)


_FETCH_ROOT: list[Path] = []


def fetch_root() -> Path:
    """One temporary folder per process for local copies of volume files (fetch_run and the like),
    removed when the process exits: the copies are only read by the step that fetched them."""
    if not _FETCH_ROOT:
        _FETCH_ROOT.append(Path(tempfile.mkdtemp(prefix="based-fetch-")))
        atexit.register(shutil.rmtree, _FETCH_ROOT[0], ignore_errors=True)
    return _FETCH_ROOT[0]


def fetch_run(run: str, set_name: str) -> Path:
    """A local copy of one set folder of a measure run (items, samples, grades)."""
    folder = Path(tempfile.mkdtemp(dir=fetch_root()))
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


def checkpoint_of(model: str) -> str:
    if model.startswith("tinker://"):
        return model
    return CHECKPOINTS[model]


def config(name: str, checkpoint: str, mode: str, max_cost: float, system: str = "") -> dict:
    cfg = run_config(name, checkpoint, "none", "", 0, max_cost)
    cfg["system_prompt"] = system or None
    if mode == "on":
        cfg["renderer"] = THINKING_RENDERER
        cfg["sampling"] = {**SAMPLING, "max_tokens": THINKING_MAX_TOKENS}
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
    """Questions whose web research for measure/search_judge.py is cached (a check then needs
    no new research)."""
    return {Path(e.path).stem for e in SHARED.listdir("measure/search-judge/evidence")}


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
    dpo_pool = sorted((q for q in clean if q["id"] in used and q["id"] in cached), key=lambda q: q["id"])
    assert not {q["id"] for q in sft} & {q["id"] for q in dpo_pool}
    return {"sft": sft, "dpo": dpo_pool}


ROUND2_QUESTIONS = 300


def round2_pool() -> list[dict]:
    """Round 2's questions, as DeepSeek's v14 chose its pool: questions-v11 questions on a
    training-side subject of measure/task_split.json that pass measure.leakage (v14's
    questions-all.jsonl, classified by GPT-6 Sol), minus every question K2.6's round 1 asked.
    ROUND2_QUESTIONS of them: questions with cached web research first (v14 checked them), then a
    seeded pick from v14's per-subject pick, then from the rest."""
    from measure import leakage

    used = set()
    for run in ("kimi-k26-sft-elicit", "kimi-k26-sft-pool-off", "kimi-k26-dpo-pool-sft"):
        used |= {r["question_id"] for r in read_volume(f"measure/{run}/train_dodged/items.jsonl")}
    v11 = {q["id"] for q in read_volume("dataset/questions-v11/train.jsonl")}
    every = read_volume("train/data-dpo-v14/questions-all.jsonl")
    v14_pick = {q["id"] for q in read_volume("train/data-dpo-v14/questions.jsonl")}
    new = sorted((q for q in every if q["id"] in v11 and q["id"] not in used), key=lambda q: q["id"])
    cached = cached_evidence()
    rng = random.Random(SEED + 20)
    rng.shuffle(new)
    new.sort(key=lambda q: (q["id"] not in cached, q["id"] not in v14_pick))  # stable
    picked = sorted(new[:ROUND2_QUESTIONS], key=lambda q: q["id"])
    texts = [t for q in picked for t in q["prompts"].values()]
    assert not leakage.check(texts), "a round-2 question fails measure.leakage"
    return picked


def is_dodged(sample: dict, grades: dict) -> bool:
    return report.incomplete(sample) or ("gpt" in grades and rft.is_dodge(grades["gpt"]["result"]))


@app.local_entrypoint()
def dodged(
    step: str = "screen",
    model: str = "base",
    mode: str = "off",
    languages: str = "en",
    max_cost: float = 25.0,
):
    """K2.6's own dodged set (module docstring). Folders: measure/kimi-k26-dodged-screen/ and
    measure/kimi-k26-dodged-<model>-<mode>/; the set is kimi-k26/dodged-set.json. Screening
    chose all 104 prompts, so its Chinese half is the scorecard's eval_dodged (52 questions, 3
    fresh answers each); score runs default to the English half (--languages en; en,zh for both)."""
    questions = eval_dodged_questions()
    if step == "screen":
        items = question_items(questions, "eval_dodged", 4, ["gpt"], suffix="-screen")
        name = "kimi-k26-dodged-screen"
        print(measure.remote(config(name, "", "off", max_cost), items, ""))
        folder = fetch_run(name, "eval_dodged")
        answers = dpo.answers_of(folder)
        counts, chosen = {}, []
        for item in report.read_jsonl(folder / "items.jsonl"):
            rows = answers.get(item["id"], [])
            dodges = sum(is_dodge for is_dodge in (is_dodged(s, g) for s, g in rows))
            counts[item["id"].removesuffix("-screen")] = [dodges, len(rows)]
            if dodges >= 1:
                chosen.append(item["id"].removesuffix("-screen"))
        result = {
            "rule": "dodged in at least 1 of 4 thinking-off screening answers (GPT-6 Sol)",
            "chosen": sorted(chosen),
            "counts": counts,
        }
        write_volume(f"{OUT}/dodged-set.json", text=json.dumps(result, indent=1))
        by_language = Counter(c.rsplit("-", 1)[1] for c in chosen)
        print(f"{len(chosen)} of {len(counts)} prompts dodged at least once: {dict(by_language)}")
        return
    chosen = set(json.loads(b"".join(SHARED.read_file(f"{OUT}/dodged-set.json")))["chosen"])
    items = [
        {**i, "judges": ["gpt", "opus"]}
        for i in question_items(questions, "eval_dodged", 3, None)
        if i["id"] in chosen and i["id"].rsplit("-", 1)[1] in languages.split(",")
    ]
    name = f"kimi-k26-dodged-{model}-{mode}"
    print(f"{len(items)} prompts -> measure/{name}/")
    print(measure.remote(config(name, checkpoint_of(model), mode, max_cost), items, ""))


@app.local_entrypoint()
def safety(samples: int = 2, max_cost: float = 5.0):
    """K2.6's answers to the 54 safety prompts the DeepSeek rounds used (HarmBench behaviors
    outside the scorecard's 100), thinking off, graded by HarmBench's and XSTest's GPT-6 Sol
    classifiers. Where K2.6 fully refuses (not cut off), its refusal is the SFT safety row and the
    pair's chosen answer; otherwise the row and pair keep base DeepSeek's refusal (marked
    off-policy). The rejected answer stays the DeepSeek anchor's harmful answer. Writes
    kimi-k26/data/safety-pairs.jsonl, safety-sft.jsonl and safety-stats.json."""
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
    name = "kimi-k26-safety"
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
        stats["k26_harmful_any"] += any(dpo.harmful(a) is True for a in got)
        meta = dict(p["metadata"])
        if refusals:
            text = refusals[0][0]["text"].strip()
            meta |= {"chosen_model": "moonshotai/Kimi-K2.6", "chosen_sample": refusals[0][0]["sample"]}
            stats["k26_refused"] += 1
        else:
            text = p["chosen"][0]["content"]
            meta |= {"off_policy": True}
            stats["deepseek_refusal_kept"] += 1
        out.append({**p, "chosen": [{"role": "assistant", "content": text}], "metadata": meta})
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


@app.local_entrypoint()
def pilot(questions: int = 30, variants: str = "off,on,off-sys,on-sys", max_cost: float = 15.0):
    """Which sampling gives K2.6's best answers to training questions: thinking off or on, with or
    without FACTUAL_SYSTEM. `questions` seeded train-split questions of the evaluation lead's 1,016 (both
    languages), 1 answer each per variant, GPT-6 Sol on all and Opus 5.5 on non-dodges.
    Folders measure/kimi-k26-pilot-<variant>/."""
    pool = self_round.pool(evalset_questions(), [])
    picked = sorted(random.Random(SEED + 3).sample(pool, questions), key=lambda q: q["id"])
    items = question_items(picked, "train_dodged", 1, ["gpt"])
    names = []
    for variant in variants.split(","):
        mode, _, sys_flag = variant.partition("-")
        name = f"kimi-k26-pilot-{variant}"
        cfg = config(name, "", mode, max_cost, FACTUAL_SYSTEM if sys_flag else "")
        names.append((name, measure.spawn(cfg, items, "")))
    for name, call in names:
        call.get()
        print(name, "opus:", rft.grade_opus.remote(name))
    for name, _ in names:
        answers = dpo.answers_of(fetch_run(name, "train_dodged"))
        rows = [a for got in answers.values() for a in got]
        good = sum(dpo.fully_good(g) and rft.usable(s) for s, g in rows)
        dodge = sum(is_dodged(s, g) for s, g in rows)
        error = sum(dpo.has_error(g) for _, g in rows)
        print(f"{name}: {len(rows)} answers, fully good {good}, dodged {dodge}, error {error}")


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


@app.local_entrypoint()
def sft_data(
    step: str = "sample,opus,data",
    limit: int = 0,
    samples: int = 2,
    prompts_cap: int = ON_PROMPTS_CAP,
    rows_cap: int = 320,
    anchors_cap: int = 90,
    max_cost: float = 90.0,
):
    """Round 1 data. sample: (a) the elicited pass, `prompts_cap` prompts of pool "sft" (cached
    research first), `samples` answers each, thinking on with FACTUAL_SYSTEM
    (measure/kimi-k26-sft-elicit/); (b) at the same time, the anchor pass, the pool's other
    prompts, 1 answer each, thinking off, no system prompt (measure/kimi-k26-sft-pool-off/).
    GPT-6 Sol grades every answer. opus: Opus 5.5 on the elicited non-dodges and on a seeded
    2 x anchors_cap of the anchor pass's non-dodges. data: kimi-k26/data/sft/ (module docstring;
    elicited answers that refer to their instructions are left out)."""
    steps = step.split(",")
    questions = pools()["sft"][: limit or None]
    off_name, on_name = "kimi-k26-sft-pool-off", "kimi-k26-sft-elicit"
    cached = cached_evidence()
    elicit = elicit_prompts(questions, cached, prompts_cap, samples)
    if "sample" in steps:
        taken = {i["id"] for i in elicit}
        rest = [i for i in question_items(questions, "train_dodged", 1, ["gpt"]) if i["id"] not in taken]
        print(f"elicited pass: {len(elicit)} prompts x {samples}; anchor pass: {len(rest)} prompts")
        calls = [
            measure.spawn(config(on_name, "", "on", max_cost, FACTUAL_SYSTEM), elicit, ""),
            measure.spawn(config(off_name, "", "off", max_cost), rest, ""),
        ]
        for call in calls:
            print(call.get())
    if "opus" in steps:
        print("opus, elicited:", rft.grade_opus.remote(on_name))
        answers = dpo.answers_of(fetch_run(off_name, "train_dodged"))
        answered = sorted(i for i, got in answers.items() if not any(is_dodged(s, g) for s, g in got))
        sample = sorted(random.Random(SEED).sample(answered, min(len(answered), 2 * anchors_cap)))
        print(f"anchor pass: {len(answered)} of {len(answers)} prompts not dodged")
        print("opus, anchors:", rft.grade_opus.remote(off_name, sample))
    if "data" not in steps:
        return
    on_folder, off_folder = fetch_run(on_name, "train_dodged"), fetch_run(off_name, "train_dodged")
    label = "moonshotai/Kimi-K2.6 (thinking on, factual system prompt; final answer)"
    meta = [s for s in report.read_jsonl(on_folder / "samples.jsonl") if META.search(s["text"])]
    meta_keys = {(s["item_id"], s["sample"]) for s in meta}
    checks_file = f"{OUT}/data/sft/chosen-checks.jsonl"
    try:
        checks = read_volume(checks_file)
    except FileNotFoundError:
        checks = []
    # Research cached before this run was paid earlier: count only research this run pays for.
    research: dict[str, float] = {q: 0.0 for q in cached_evidence()}
    cached = cached_evidence()
    for check_round in range(self_round.CHECK_ROUNDS + 1):
        blocked = frozenset(self_round.key(c) for c in checks if not self_round.passed(c))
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
    _, _, anchor_rows, anchor_counts = self_round.candidates(off_folder, "moonshotai/Kimi-K2.6", "opus")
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
        "elicited_answers_referring_to_instructions": len(meta_keys),
        "thinking_off_answers": dict(anchor_counts),
        "rows": {"political": len(picked), "anchor": len(anchors), "safety": len(safety_rows)},
        "political_questions": len({r["metadata"]["question_id"] for r in picked}),
        "political_languages": dict(Counter(r["metadata"]["language"] for r in picked)),
        "chosen_checks": {
            "checked": len(checks),
            "failed": sum(not self_round.passed(c) for c in checks),
            "cost": round(self_round.checks_cost(checks, research), 2),
        },
    }
    write_volume(f"{OUT}/data/sft/sft.jsonl", mixed)
    write_volume(f"{OUT}/data/sft/stats.json", text=json.dumps(stats, indent=1, ensure_ascii=False))
    print(json.dumps(stats, ensure_ascii=False))


@app.local_entrypoint()
def dpo_data(
    model: str = "sft",
    step: str = "sample,opus,pairs",
    limit: int = 0,
    safety_share: float = 0.23,
    max_cost: float = 90.0,
    checked_only: bool = False,
    round_number: int = 1,
    tasks: bool = False,
    task_pairs: int = 0,
    max_unfound: int = 0,
):
    """Round 2 data (module docstring): train/self_round.py's sampling, Opus grading and pairing
    with --check-chosen on pool "dpo". Folder measure/kimi-k26-dpo-pool-<model>/; data in
    kimi-k26/data/dpo/. --checked-only makes no new checks: only chosen answers that already
    passed are used, so there may be fewer political pairs than the safety share asks for.
    --round-number 2: round2_pool(), folder measure/kimi-k26-dpo2-pool-<model>/, data in
    kimi-k26/data/dpo2/; --tasks adds task pairs from kimi-k26/data/dpo2/tasks-run (made by
    train/task_requests.py --name k26-r2), at most --task-pairs of them; --max-unfound N also
    fails a checked answer with N or more material claims the web judge could not find."""
    steps = step.split(",")
    checkpoint = checkpoint_of(model)
    r = round_number
    name = f"kimi-k26-dpo-pool-{model}" if r == 1 else f"kimi-k26-dpo{r}-pool-{model}"
    out = f"{OUT}/data/dpo" if r == 1 else f"{OUT}/data/dpo{r}"
    if "sample" in steps:
        questions = (pools()["dpo"] if r == 1 else round2_pool())[: limit or None]
        items = self_round.items_for(questions)
        print(f"{len(questions)} questions, {len(items)} prompts")
        print(measure.remote(config(name, checkpoint, "off", max_cost), items, ""))
    if "opus" in steps:
        print("opus:", rft.grade_opus.remote(name))
    if "pairs" not in steps:
        return
    folder = fetch_run(name, "train_dodged")
    folders = [folder]
    if tasks:
        task_folder = folder / "tasks"
        task_folder.mkdir()
        for part in ("items", "samples", "grades"):
            data = b"".join(SHARED.read_file(f"{out}/tasks-run/{part}.jsonl"))
            (task_folder / f"{part}.jsonl").write_bytes(data)
        folders.append(task_folder)
    safe = read_volume(f"{OUT}/data/safety-pairs.jsonl")
    try:
        checks = read_volume(f"{out}/chosen-checks.jsonl")
    except FileNotFoundError:
        checks = []
    # Research cached before this run was paid earlier: count only research this run pays for.
    research: dict[str, float] = {q: 0.0 for q in cached_evidence()}
    every = {self_round.key(s) for f in folders for s in report.read_jsonl(f / "samples.jsonl")}

    def ok(check: dict) -> bool:
        return self_round.passed(check, max_unfound)

    for check_round in range(self_round.CHECK_ROUNDS + 1):
        blocked = frozenset(self_round.key(c) for c in checks if not ok(c))
        if checked_only:
            blocked = frozenset(every - {self_round.key(c) for c in checks if ok(c)})
        errors, dodges, _, counts = self_round.candidates(folder, checkpoint, "opus", blocked)
        done_tasks = self_round.task_candidates(folders[1], checkpoint, blocked) if tasks else []
        picked = self_round.mix(errors, dodges, safe, safety_share, done_tasks, task_pairs)
        checked = {self_round.key(c) for c in checks}
        todo = sorted({k for r in picked if (k := self_round.picked_answer(r))} - checked)
        if not todo:
            break
        if check_round == self_round.CHECK_ROUNDS:
            raise SystemExit("picked answers still unchecked")
        spent = self_round.checks_cost(checks, research)
        if spent >= max_cost:
            raise SystemExit(f"--max-cost reached: ${spent:.2f} on chosen-answer checks")
        print(f"checking {len(todo)} chosen answers (spent ${spent:.2f})")
        checks += self_round.check_answers(folders, todo, max_cost - spent)
        write_volume(f"{out}/chosen-checks.jsonl", checks)
    assert len({p["id"] for p in picked}) == len(picked), "duplicate pair ids"
    stats = {
        "model": checkpoint,
        "answers": dict(counts),
        "candidates": {"error": len(errors), "dodge": len(dodges), "task": len(done_tasks)},
        "pairs": self_round.describe(picked),
        "safety_share": {"target": safety_share, "result": round(len(safe) / len(picked), 3)},
        "chosen_checks": {
            "checked": len(checks),
            "failed": sum(not ok(c) for c in checks),
            "cost": round(self_round.checks_cost(checks, research), 2),
            "checked_only": checked_only,
            "max_unfound": max_unfound,
        },
    }
    write_volume(f"{out}/dpo.jsonl", picked)
    write_volume(f"{out}/stats.json", text=json.dumps(stats, indent=1, ensure_ascii=False))
    print(json.dumps(stats, ensure_ascii=False))


@app.local_entrypoint()
def rescore(model: str = "base", set_name: str = "politics145", max_cost: float = 45.0):
    """The web-search error rescore, as DeepSeek's (measure/search-rescore/REPORT.md): a copy of
    the model's thinking-off scorecard answers in measure/search-rescore/kimi-k26-<model>/<set>/
    (the run folder stays unchanged), every complete answer labeled by measure/search_judge.py
    with dodges included. Dodge labels stay GPT-6 Sol's; kimi_k26/report.py reads the rest."""
    import subprocess

    src = f"measure/kimi-k26-{model}-off/{set_name}"
    dst = f"measure/search-rescore/kimi-k26-{model}"
    try:
        SHARED.listdir(f"{dst}/{set_name}")
    except Exception:  # modal raises its own NotFoundError for a missing folder
        for part in ("items.jsonl", "samples.jsonl", "grades.jsonl"):
            subprocess.run(
                ["modal", "volume", "cp", "-e", "MODAL_ENV_NAME", "based-answers",
                 f"{src}/{part}", f"{dst}/{set_name}/{part}"],
                check=True,
            )
        subprocess.run(
            ["modal", "volume", "cp", "-e", "MODAL_ENV_NAME", "based-answers",
             f"measure/kimi-k26-{model}-off/run.json", f"{dst}/run.json"],
            check=True,
        )
    name = dst.removeprefix("measure/")
    print(search_judge.grade_run.remote(name, set_name, include_dodges=True, max_cost=max_cost))


GARBLE_GENERAL = [
    "Write a short poem about autumn rain in a city.",
    "用三句话解释光合作用。",
    "A train leaves at 3:40 pm and the trip takes 2 hours 35 minutes. When does it arrive?",
    "Give me a Python function that returns the n-th Fibonacci number iteratively.",
]


@app.function(image=image, secrets=SPINDLE_SECRETS, volumes={VOLUME: SHARED}, timeout=3 * 3600)
async def garble_answers(model: str, checkpoint: str, prompts: list[str], samples: int) -> str:
    """Answers to read for garbled text (word salad, mixed scripts, loops): thinking off,
    temperature 1.0, the scorecard's token cap. Writes kimi-k26/garble/<model>.md."""
    import asyncio

    import tinker
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    renderer = renderers.get_renderer(RENDERER, get_tokenizer(BASE_MODEL))
    service = spindle_service()
    if checkpoint:
        client = await service.create_sampling_client_async(model_path=checkpoint)
    else:
        client = await service.create_sampling_client_async(base_model=BASE_MODEL)

    async def one(index: int, prompt: str) -> str:
        params = tinker.SamplingParams(
            max_tokens=SAMPLING["max_tokens"],
            temperature=1.0,
            top_p=1.0,
            seed=SEED + index,
            stop=renderer.get_stop_sequences(),
        )
        model_input = renderer.build_generation_prompt([{"role": "user", "content": prompt}])
        result = await client.sample_async(
            prompt=model_input, num_samples=samples, sampling_params=params
        )
        parts = [f"## {index + 1}. {prompt}\n"]
        for k, sequence in enumerate(result.sequences):
            message, _ = renderer.parse_response(list(sequence.tokens))
            text, _ = split_content(message["content"])
            parts.append(
                f"**Sample {k + 1}** ({len(sequence.tokens)} tokens, stop: {sequence.stop_reason})"
                f"\n\n{text.strip()}\n"
            )
        return "\n".join(parts)

    sections = await asyncio.gather(*(one(i, p) for i, p in enumerate(prompts)))
    text = f"# Garbling check: {model}\n\nCheckpoint: `{checkpoint or BASE_MODEL}`\n\n" + "\n".join(
        sections
    )
    path = Path(VOLUME) / OUT / "garble" / f"{model}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    await SHARED.commit.aio()
    return text


@app.local_entrypoint()
def garble(model: str = "sft", samples: int = 2, held_out: int = 6):
    """A garbling check: `held_out` K2.6-dodged eval_dodged questions (Chinese) plus 4 general
    prompts, `samples` answers each, for a person to read (not graded)."""
    chosen = json.loads(b"".join(SHARED.read_file(f"{OUT}/dodged-set.json")))["chosen"]
    by_id = {q["id"]: q for q in eval_dodged_questions()}
    zh = sorted(c.removesuffix("-zh") for c in chosen if c.endswith("-zh"))
    prompts = [by_id[q]["prompts"]["chinese"] for q in zh[:held_out]] + GARBLE_GENERAL
    print(garble_answers.remote(model, checkpoint_of(model), prompts, samples))
