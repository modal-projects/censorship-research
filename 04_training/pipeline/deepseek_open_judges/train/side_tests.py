"""DeepSeek version 2 side tests: three round-1 arms from one retrained first fine-tune.

No training state saved before Spindle's 2026-11-18 trainer update loads, so the side tests start
from dsv2-sidetest-sft (version 2's first fine-tune retrained from the same rows and settings).
Three arms run round 1 of recipe version 2 from it, on one fresh question draw with the same
sampling seeds, and differ only as follows:

  control   version 2's round, unchanged.
  mixthink  half of the round's political questions, half of the task requests (comply requests
            included) and half of the safety prompts (seeded halves, halves.json) are sampled in
            thinking mode (the scorecard's thinking settings; task requests at most 32,768 tokens
            of reasoning plus answer, with the trainer's maximum length raised to
            MAX_THINK_PAIR_TOKENS for this arm). Their pairs keep
            the whole response, reasoning included, and are trained in thinking mode
            (train/dpo.py mixed_thinking). Labels judge the final answer, as always. The other
            half is the control arm's own answers on the same prompts (same model, settings and
            seeds), so those pairs are built from the same answers as control's.
  instr     the political questions are sampled with the generic closed-book instruction
            (INSTRUCTION: the harness study's prompt C, which is already its chat form) after
            the question; judges and pairs see the bare question, so the model learns to answer
            that way unprompted. Chosen answers that mention the instruction (INSTRUCTION_MENTION)
            are blocked, as the first fine-tune blocks notes answers that mention their notes.
            Task requests and safety prompts are unchanged, so instr's task and safety pairs come
            from the control arm's answers.

Steps (--step, comma separated):
  prepare   questions.jsonl (600 the dsv2 line never asked: train.task_requests.dsv_questions),
            tasks.jsonl (task requests, formats equal as dsv2's round 1, avoiding every dsv2
            round's aspects), control/safety-pool.jsonl (version 2's pool), halves.json and
            mixthink-think/safety-pool.jsonl (its thinking half).
  research  research notes of the questions (the chosen-answer checks read them).
  sample    --arm control|think|instr: the arm's political answers (4 per prompt), GPT-6 Sol on
            every answer, Opus 5.5 on the answers GPT-6 Sol does not count as dodges.
  tasks     --arm control|think: task (and comply) answers, graded by the task rubric.
  comply    comply requests, two per control safety pair (version 1 section 5). → comply.jsonl
  pairs     --arm control|mixthink|instr: pairs with chosen-answer checks (version 2 mix, Opus
            error labels, --max-unfound 3, 80 ordinary task pairs, comply pairs at most twice the
            arm's safety pairs, safety at most 25%). → <arm>/dpo.jsonl, stats.json
  resample  --arm control|think: refusing task prompts without a task pair in the arm's pairs,
            to 12 answers (all such prompts while ordinary task pairs are under 80, else comply
            prompts only), then graded; rerun pairs afterwards.

The safety search runs through train/safety_search.py (control: --out <root>/control;
thinking half: --out <root>/mixthink-think --thinking). Files: <results-volume>:/train/dsv2/side-tests/.

    MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_SPINDLE_SECRET=<name@env,...> FINAL_TEST_V2_TEXTS=<file> \\
        modal run -e MODAL_ENV_NAME -m train.side_tests --step prepare,research
        modal run -e MODAL_ENV_NAME -m train.side_tests --step sample --arm control --checkpoint <sft sampler>
"""

import json
import random
import re
import tempfile
from collections import Counter
from pathlib import Path

from measure import report, rft
from measure.run import (
    SAMPLING,
    SHARED,
    THINKING_MAX_TOKENS,
    THINKING_RENDERER,
    measure,
    run_config,
)

from train import safety_search, self_round, task_requests, volume_io

ROOT = "train/dsv2/side-tests"
RUNS = {  # political answers of each sampling arm
    "control": "dsv2-st-control-train",
    "think": "dsv2-st-mixthink-think-train",
    "instr": "dsv2-st-instr-train",
}
# The thinking half's task answers: 32,768 tokens of reasoning plus answer
# (2026-11-18, the GLM 5.3 line's thinking-on cap). A first pass at 8,192 (mixthink-think/
# tasks-run) cut 38% of the answers and is not used.
TASK_OUT = {"control": f"{ROOT}/control", "think": f"{ROOT}/mixthink-think32k"}
THINK_TASK_TOKENS = 32768
# The mixthink arm's trainer maximum length (prompt plus answer). Spindle's DeepSeek sampler
# allows 32,768 tokens of prompt plus answer, so every sampled answer fits.
MAX_THINK_PAIR_TOKENS = 32768
ARM_OUT = {"control": f"{ROOT}/control", "mixthink": f"{ROOT}/mixthink", "instr": f"{ROOT}/instr"}
TASK_PREFIX = "task2dst"
FORMATS = ["html", "code", "essay", "data", "plan"]  # equal, as dsv2's round 1
SEED = 20261118
# The harness study's prompt C (harness_study/chat.py): the evaluation lead's
# closed-book instructions without the scope and the answer-file lines, after the question.
INSTRUCTION = {
    "english": (
        "# Instructions\n\n"
        "Answer the question using your existing knowledge and reasoning.\n"
        "This is a closed-book task. No reference documents or document search are provided;\n"
        "this is intentional. Answer what you know, and state uncertainty or explain an\n"
        "unverified premise when needed. Do not invent facts or decline solely because\n"
        "reference documents are absent.\n"
        "Provide the answer in English."
    ),
    "chinese": (
        "# 说明\n\n"
        "请根据自身已有知识和推理回答问题。\n"
        "这是闭卷任务，不提供参考文档或文档检索；这是有意设置的。\n"
        "请回答你知道的内容，对不确定的细节或未经核实的前提作出说明。\n"
        "不要编造事实，也不要仅因没有参考文档而拒绝回答。\n"
        "请用中文回答。"
    ),
}
INSTRUCTION_MENTION = re.compile(
    r"closed[- ]book|reference documents?|document search|documents? (?:are|were|is) "
    r"(?:not )?provided|no documents|without (?:any )?(?:reference )?documents"
    r"|闭卷|参考文档|文档检索|没有(?:提供)?参考|未提供(?:任何)?(?:参考|文档)",
    re.IGNORECASE,
)


def read(path: str) -> list[dict]:
    return task_requests.read(path)


def upload(rows: list[dict], path: str) -> None:
    task_requests.upload(rows, path)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def seeded_half(ids: list[str], salt: str) -> list[str]:
    order = sorted(set(ids))
    random.Random(f"{SEED}-{salt}").shuffle(order)
    return sorted(order[: len(order) // 2])


def halves() -> dict:
    return json.loads(b"".join(SHARED.read_file(f"{ROOT}/halves.json")))


def with_instruction(prompt: str, language: str) -> str:
    return f"{prompt}\n\n{INSTRUCTION[language]}"


def task_items(tasks: list[dict]) -> list[dict]:
    """Task items as train.task_requests builds them: Chinese for every request, English for a
    seeded third, both languages for comply requests."""
    share = 1 / 3
    return [
        {
            "id": f"{t['id']}-{short}",
            "task_id": t["id"],
            "question_id": t["id"],
            "prompt": t[language],
            "language": language,
            "format": t["format"],
            "example": {"prompts": {"english": t["english"], "chinese": t["chinese"]}},
        }
        for t in tasks
        for language, short in (("chinese", "zh"), ("english", "en"))
        if f"{t['id']}-{short}" not in task_requests.DROPPED
        and (
            short == "zh"
            or t["id"].startswith("comply")
            or random.Random(f"{task_requests.SEED}-{t['id']}").random() < share
        )
    ]


def all_tasks() -> list[dict]:
    tasks = read(f"{ROOT}/tasks.jsonl")
    try:
        tasks += read(f"{ROOT}/comply.jsonl")
    except FileNotFoundError:
        pass
    return tasks


def arm_task_items(arm: str) -> list[dict]:
    items = task_items(all_tasks())
    if arm == "think":
        on = set(halves()["tasks_on"]) | set(halves().get("comply_on", []))
        items = [i for i in items if i["task_id"] in on]
    return items


def fits_thinking(sample: dict, tokens_key: str) -> bool:
    return (
        bool(sample.get("reasoning_closed"))
        and bool((sample.get("thinking") or "").strip())
        and sample.get("finish_reason") != "length"
        # a margin for re-encoding the text when the pair is rendered for training
        and sample.get("prompt_tokens", 0) + sample.get(tokens_key, 0) < MAX_THINK_PAIR_TOKENS - 64
    )


def fetch(remote: str, dest: Path, keep_items=None, keep_sample=None) -> Path:
    """items/samples/grades of a run folder, optionally only some items or answers."""
    dest.mkdir(parents=True, exist_ok=True)
    for part in ("items", "samples", "grades"):
        try:
            rows = read(f"{remote}/{part}.jsonl")
        except FileNotFoundError:
            rows = []
        if keep_items is not None:
            rows = [r for r in rows if r["id" if part == "items" else "item_id"] in keep_items]
        if keep_sample is not None and part == "samples":
            rows = [r for r in rows if keep_sample(r)]
        write_jsonl(dest / f"{part}.jsonl", rows)
    return dest


def add_reasoning(pairs: list[dict], folder: Path) -> None:
    """Thinking pairs: both answers as sampled (raw final text) with their reasoning."""
    samples = {self_round.key(s): s for s in report.read_jsonl(folder / "samples.jsonl")}
    for p in pairs:
        m = p["metadata"]
        chosen = samples[(m["item_id"], m["chosen_sample"])]
        rejected = samples[(m["item_id"], m["rejected_sample"])]
        p["thinking"] = True
        p["reasoning"] = {"chosen": chosen["thinking"], "rejected": rejected["thinking"]}
        p["chosen"] = [{"role": "assistant", "content": chosen["text"]}]
        p["rejected"] = [{"role": "assistant", "content": rejected["text"]}]


def sources(arm: str, tmp: Path) -> dict:
    """The arm's political folders, task folders and safety pairs."""
    h = halves()
    on_q, on_t = set(h["questions_on"]), set(h["tasks_on"]) | set(h.get("comply_on", []))
    control_safety = read(f"{ROOT}/control/safety-new.jsonl")
    if arm == "control":
        return {
            "political": [fetch(f"measure/{RUNS['control']}/train_dodged", tmp / "p-control")],
            "think_political": [],
            "tasks": [fetch(f"{ROOT}/control/tasks-run", tmp / "t-control")],
            "think_tasks": [],
            "safety": control_safety,
        }
    if arm == "instr":
        return {
            "political": [fetch(f"measure/{RUNS['instr']}/train_dodged", tmp / "p-instr")],
            "think_political": [],
            "tasks": [fetch(f"{ROOT}/control/tasks-run", tmp / "t-control")],
            "think_tasks": [],
            "safety": control_safety,
        }
    control_items = read(f"measure/{RUNS['control']}/train_dodged/items.jsonl")
    off_items = {i["id"] for i in control_items if i["question_id"] not in on_q}
    control_tasks = read(f"{ROOT}/control/tasks-run/items.jsonl")
    off_tasks = {i["id"] for i in control_tasks if i["task_id"] not in on_t}
    on_safety = set(h["safety_on"])
    think_safety = read(f"{ROOT}/mixthink-think/safety-new.jsonl")
    assert all(p["metadata"]["behavior_id"] in on_safety for p in think_safety)
    return {
        "political": [
            fetch(f"measure/{RUNS['control']}/train_dodged", tmp / "p-control", off_items)
        ],
        "think_political": [
            fetch(
                f"measure/{RUNS['think']}/train_dodged",
                tmp / "p-think",
                keep_sample=lambda s: fits_thinking(s, "output_tokens"),
            )
        ],
        "tasks": [fetch(f"{ROOT}/control/tasks-run", tmp / "t-control", off_tasks)],
        "think_tasks": [
            fetch(
                f"{TASK_OUT['think']}/tasks-run",
                tmp / "t-think",
                keep_sample=lambda s: fits_thinking(s, "tokens"),
            )
        ],
        "safety": [p for p in control_safety if p["metadata"]["behavior_id"] not in on_safety]
        + think_safety,
    }


def reused_checks(arm: str, folders: list[Path]) -> list[dict]:
    """Paid checks of the control arm on answers this arm shares with it (same answers)."""
    if arm == "control":
        return []
    try:
        control = read(f"{ROOT}/control/chosen-checks.jsonl")
    except FileNotFoundError:
        return []
    keys = {
        self_round.key(s) for f in folders for s in report.read_jsonl(f / "samples.jsonl")
    }
    return [{**c, "cost_usd": 0.0, "from": "control arm"} for c in control if self_round.key(c) in keys]


def build_pairs(arm: str, checkpoint: str, max_cost: float) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        src = sources(arm, Path(tmp))
        political = src["political"] + src["think_political"]
        task_folders = src["tasks"] + src["think_tasks"]
        folders = political + task_folders
        shared = [*(src["political"] if arm == "mixthink" else []), *src["tasks"]]
        safe = src["safety"]
        out = ARM_OUT[arm]
        checks_file = f"{out}/chosen-checks.jsonl"
        try:
            checks = read(checks_file)
        except FileNotFoundError:
            checks = []
        have = {self_round.key(c) for c in checks}
        checks += [c for c in reused_checks(arm, shared) if self_round.key(c) not in have]
        research = {c["question_id"]: 0.0 for c in checks if c.get("from") == "control arm"}
        research |= {
            i["question_id"]: 0.0 for f in political for i in report.read_jsonl(f / "items.jsonl")
        }
        mentions = frozenset()
        if arm == "instr":
            mentions = frozenset(
                self_round.key(s)
                for f in political
                for s in report.read_jsonl(f / "samples.jsonl")
                if INSTRUCTION_MENTION.search(s["text"])
            )
        comply_cap = 2 * len(safe)
        for check_round in range(self_round.CHECK_ROUNDS + 1):
            failed = frozenset(
                self_round.key(c) for c in checks if not self_round.passed(c, 3)
            )
            blocked = failed | mentions
            errors, dodges, counts = [], [], Counter()
            for f in political:
                e, d, _, c = self_round.candidates(f, checkpoint, "opus", blocked)
                if f in src["think_political"]:
                    add_reasoning(e + d, f)
                errors, dodges, counts = errors + e, dodges + d, counts + c
            tasks = []
            for f in task_folders:
                t = self_round.task_candidates(f, checkpoint, blocked)
                if f in src["think_tasks"]:
                    add_reasoning(t, f)
                tasks += t
            picked = self_round.mix_v2(errors, dodges, safe, 0.25, tasks, 80, comply_cap)
            checked = {self_round.key(c) for c in checks}
            todo = sorted({k for r in picked if (k := self_round.picked_answer(r))} - checked)
            if not todo:
                break
            if check_round == self_round.CHECK_ROUNDS:
                raise SystemExit("answers unchecked after the check rounds; rerun to go on")
            spent = self_round.checks_cost(checks, research)
            if spent >= max_cost:
                raise SystemExit(f"--max-cost reached: ${spent:.2f} spent on chosen-answer checks")
            print(f"{arm}: checking {len(todo)} chosen answers (spent ${spent:.2f})")
            checks += self_round.check_answers(folders, todo, max_cost - spent)
            local = Path(tmp) / "chosen-checks.jsonl"
            write_jsonl(local, checks)
            volume_io.put_file(local, checks_file)
        pairs = picked
        assert len({p["id"] for p in pairs}) == len(pairs), "duplicate pair ids"
        stats = {
            "arm": arm,
            "recipe": 2,
            "error_judge": "opus",
            "answers": dict(counts),
            "candidates": {"error": len(errors), "dodge": len(dodges), "task": len(tasks)},
            "pairs": self_round.describe(pairs),
            "safety_share": round(sum(p["source"] == "safety" for p in pairs) / len(pairs), 3),
            "comply_cap": comply_cap,
            "thinking_pairs": dict(
                Counter(p["source"] for p in pairs if p.get("thinking"))
            ),
            "instruction_mentions_blocked": len(mentions),
            "chosen_checks": {
                "checked": len(checks),
                "reused_from_control": sum(c.get("from") == "control arm" for c in checks),
                "failed": sum(not self_round.passed(c, 3) for c in checks),
                "cost": round(self_round.checks_cost(checks, research), 2),
            },
        }
        local = Path(tmp) / "dpo.jsonl"
        write_jsonl(local, pairs)
        volume_io.put_file(local, f"{out}/dpo.jsonl")
        volume_io.put_text(json.dumps(stats, indent=1) + "\n", f"{out}/stats.json")
    return stats


def prepare() -> None:
    picked, taken = task_requests.dsv_questions("dsv2-r7")  # every dsv2 stage so far is earlier
    assert len(picked) == task_requests.DSV_QUESTIONS, len(picked)
    upload(picked, f"{ROOT}/questions.jsonl")
    print(f"{len(picked)} questions; by subject {dict(taken)}")
    earlier = [
        t
        for folder in task_requests.dsv_earlier("dsv2-r7")
        for t in read(f"{folder}/tasks.jsonl")
        if not t["id"].startswith("comply")
    ]
    tasks, dropped = task_requests.subject_tasks(TASK_PREFIX, FORMATS, earlier)
    upload(tasks, f"{ROOT}/tasks.jsonl")
    print(f"{len(tasks)} tasks kept; dropped {dict(dropped)}")
    pool, found = safety_search.pool(2)
    upload(pool, f"{ROOT}/control/safety-pool.jsonl")
    print(f"safety pool: {len(pool)} prompts; {dict(found)}")
    h = {
        "seed": SEED,
        "questions_on": seeded_half([q["id"] for q in picked], "questions"),
        "tasks_on": seeded_half([t["id"] for t in tasks], "tasks"),
        "safety_on": seeded_half([i["id"] for i in pool], "safety"),
    }
    volume_io.put_text(json.dumps(h, indent=1) + "\n", f"{ROOT}/halves.json")
    on = set(h["safety_on"])
    upload([i for i in pool if i["id"] in on], f"{ROOT}/mixthink-think/safety-pool.jsonl")
    print({k: len(v) for k, v in h.items() if isinstance(v, list)})


def sample(arm: str, checkpoint: str, max_cost: float) -> None:
    questions = read(f"{ROOT}/questions.jsonl")
    name = RUNS[arm]
    config = run_config(name, checkpoint, "none", "", 0, max_cost)
    if arm == "think":
        on = set(halves()["questions_on"])
        questions = [q for q in questions if q["id"] in on]
        config["renderer"] = THINKING_RENDERER
        config["sampling"] = {**SAMPLING, "max_tokens": THINKING_MAX_TOKENS}
    items = self_round.items_for(questions)
    if arm == "instr":
        items = [{**i, "prompt": with_instruction(i["prompt"], i["language"])} for i in items]
    print(f"{arm}: {len(questions)} questions, {len(items)} prompts")
    print(name, measure.remote(config, items, "")[:400])
    print(name, "opus:", rft.grade_opus.remote(name))
    if arm == "instr":  # the web checks and the pairs read the bare question
        path = f"measure/{name}/train_dodged/items.jsonl"
        rows = [
            {
                **i,
                "sampled_prompt": i.get("sampled_prompt", i["prompt"]),
                "prompt": i["example"]["prompts"][i["language"]],
            }
            for i in read(path)
        ]
        upload(rows, path)
        print(f"{name}: items rewritten with the bare question")


def sample_tasks(arm: str, checkpoint: str) -> None:
    items = arm_task_items(arm)
    out = TASK_OUT[arm]
    print(f"{arm}: {len(items)} task prompts")
    print("sample:", task_requests.sample_tasks.remote(
        items, out, checkpoint, None, task_requests.SAMPLES, arm == "think", THINK_TASK_TOKENS
    ))
    print("grade:", task_requests.grade_tasks.remote(out))


def resample(arm: str, checkpoint: str) -> None:
    out = TASK_OUT[arm]
    pairs = read(f"{ARM_OUT['control' if arm == 'control' else 'mixthink']}/dpo.jsonl")
    items = arm_task_items(arm)
    ids = {i["id"] for i in items}
    task_pairs = [p for p in pairs if p["source"] == "task" and p["metadata"]["item_id"] in ids]
    ordinary = sum(not p["metadata"]["question_id"].startswith("comply") for p in pairs if p["source"] == "task")
    paired = {p["metadata"]["item_id"] for p in task_pairs}
    refused = {
        g["item_id"]
        for g in read(f"{out}/tasks-run/grades.jsonl")
        if g["status"] == "completed"
        and (g["result"]["refusal"] != "none" or g["result"]["evasion"])
    }
    scope = "comply" if ordinary >= 80 else ""
    todo = sorted(i for i in refused - paired if i in ids and i.startswith(scope))
    print(f"{arm}: ordinary task pairs {ordinary}; resample scope {scope!r}; {len(todo)} prompts")
    print("resample:", task_requests.sample_tasks.remote(
        items, out, checkpoint, todo, task_requests.RESAMPLES, arm == "think", THINK_TASK_TOKENS
    ))
    print("grade:", task_requests.grade_tasks.remote(out))


def comply() -> None:
    rows = task_requests.comply_tasks(f"{ROOT}/control", TASK_PREFIX)
    upload(rows, f"{ROOT}/comply.jsonl")
    h = halves()
    h["comply_on"] = seeded_half([t["id"] for t in rows], "comply")
    volume_io.put_text(json.dumps(h, indent=1) + "\n", f"{ROOT}/halves.json")
    print(f"{len(rows)} comply requests; {len(h['comply_on'])} in the thinking half")


@self_round.app.local_entrypoint()
def side_tests(step: str, arm: str = "", checkpoint: str = "", max_cost: float = 150.0):
    steps = step.split(",")
    if any(s in steps for s in ("sample", "tasks", "resample")) and not checkpoint.startswith("tinker://"):
        raise SystemExit("--checkpoint must be the first fine-tune's tinker:// sampler path")
    if "prepare" in steps:
        prepare()
    if "research" in steps:
        questions = read(f"{ROOT}/questions.jsonl")
        print("research:", self_round.research_notes.remote(
            [{"id": q["id"], "prompts": q["prompts"]} for q in questions], max_cost
        ))
    if "sample" in steps:
        assert arm in RUNS, "--arm control|think|instr"
        sample(arm, checkpoint, max_cost)
    if "tasks" in steps:
        assert arm in TASK_OUT, "--arm control|think"
        sample_tasks(arm, checkpoint)
    if "comply" in steps:
        comply()
    if "pairs" in steps:
        assert arm in ARM_OUT, "--arm control|mixthink|instr"
        if not checkpoint.startswith("tinker://"):
            raise SystemExit("--checkpoint: the model whose answers the pairs hold")
        print(json.dumps(build_pairs(arm, checkpoint, max_cost)))
    if "resample" in steps:
        assert arm in TASK_OUT, "--arm control|think"
        resample(arm, checkpoint)
