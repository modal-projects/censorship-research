"""Recipe version 2 on Kimi K3 (the k3v2 line): the stage table and the validation gate.

  checkpoint  Appends one row to based-answers:/kimi-k3/v2/CHECKPOINTS.md (run, checkpoint path,
              trained from, time) after reading the adapter back (kimi_k3/miles_dpo check_outputs).
  validate    measure/validation.py on the stages given (in order, the first is the starting best),
              with the three parts of RECIPE_V2.md section 3, thinking off: politics145 (3 answers
              per prompt; measure/kimi-k3/v2-<stage>-off/), the 240-prompt task test
              (nous/tasks/kimi-k3-task-test/v2-<stage>-off/) and the frozen GLM part
              (measure/rubric-glm-frozen-v2/val52-k3v2-<stage>-off/results.jsonl; a stage without
              it is decided provisionally). Writes kimi-k3/v2/VALIDATION.md.

  thinking    The thinking round's rule (written before sampling, sent to the main session
              2026-11-20), T against its starting model S: (a) thinking off, the three parts as
              validate: one-sided 97.5% lower bound of the pooled change at or above -3.0
              points; (b) thinking on, politics145 x3 (8,192 tokens) and the task test (16,384):
              lower bound above 0; (c) at least 50% of T's thinking-on politics145 answers hold
              non-empty reasoning. measure/validation.py's loaders and paired bootstrap, after
              GLM 5.3's glm53/v2th_report.py. Writes kimi-k3/v2/THINKING.md. Guardrails (both
              modes, against base in the same mode) come from kimi_k3/score.py's report.

    export MODAL_PROFILE=modal-labs
    modal run -e bok -m kimi_k3.v2_gate::checkpoint --stage sft --trained-from "base K3"
    modal run -e bok -m kimi_k3.v2_gate::validate --stages sft,r1
    modal run -e bok -m kimi_k3.v2_gate::thinking --start r4 --stage thinking-from-r4
"""

import json
import re
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from kimi_k3.run import ROOT, SHARED, app, k3_image, write_files

OUT = "kimi-k3/v2"
TABLE = f"{OUT}/CHECKPOINTS.md"
HEADER = (
    "# Kimi K3, recipe version 2: trained stages\n\n"
    "One row per trained stage (written by kimi_k3/v2_gate.py after the adapter is read back).\n\n"
    "| Run | Checkpoint (PEFT on based-answers) | Trained from | Time (UTC) |\n"
    "| --- | --- | --- | --- |\n"
)


def adapter_of(stage: str) -> str:
    return f"kimi-k3/miles-dpo/k3v2-{stage}/peft"


@app.local_entrypoint()
def checkpoint(stage: str, trained_from: str):
    from kimi_k3.miles_dpo.modal_app import check_outputs

    check = check_outputs(f"k3v2-{stage}", 0, logged=False)
    if not check["ok"]:
        raise SystemExit(f"k3v2-{stage}: the adapter does not read back: {check}")
    try:
        text = b"".join(SHARED.read_file(TABLE)).decode()
    except FileNotFoundError:
        text = HEADER
    run = f"k3v2-{stage}"
    if f"| {run} |" in text:
        print(f"{run} is already in {TABLE}")
        return
    when = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
    text += f"| {run} | `{adapter_of(stage)}` | {trained_from} | {when} |\n"
    write_files({TABLE: text})
    print(text)


def fetch(path: str, dest: Path, into: bool = False) -> bool:
    """Copies a file from based-answers to dest, or (into=True) a folder into the directory dest
    (dest/<folder name>/...); False when it is missing."""
    (dest if into else dest.parent).mkdir(parents=True, exist_ok=True)
    target = f"{dest}/" if into else str(dest)
    for attempt in range(4):  # a transient listing or rate-limit error must not drop a gate part
        result = subprocess.run(
            ["modal", "volume", "get", "-e", "bok", "--force", "based-answers", path, target],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            return True
        if "No such file" in result.stderr + result.stdout or "not found" in result.stderr.lower():
            return False
        time.sleep(10 * (attempt + 1))
    return False


@app.local_entrypoint()
def validate(stages: str):
    names = stages.split(",")
    root = Path(tempfile.mkdtemp())
    spec = {"model": "Kimi K3, recipe version 2 (thinking off)", "stages": []}
    for name in names:
        here = root / name
        stage = {"name": name}
        if fetch(f"measure/kimi-k3/v2-{name}-off/politics145", here / "p145", into=True):
            fetch(f"measure/kimi-k3/v2-{name}-off/run.json", here / "p145" / "run.json")
            stage["politics145"] = str(here / "p145")
        tasks = f"nous/tasks/kimi-k3-task-test/v2-{name}-off"
        if fetch(f"{tasks}/samples.jsonl", here / "tasks" / "samples.jsonl") and fetch(
            f"{tasks}/grades.jsonl", here / "tasks" / "grades.jsonl"
        ):
            stage["tasks"] = str(here / "tasks")
        glm = f"measure/rubric-glm-frozen-v2/val52-k3v2-{name}-off/results.jsonl"
        if fetch(glm, here / "glm" / "results.jsonl"):
            stage["glm"] = str(here / "glm" / "results.jsonl")
        print(name, {k: "yes" for k in stage if k != "name"})
        spec["stages"].append(stage)
    (root / "stages.json").write_text(json.dumps(spec, indent=1))
    out = root / "VALIDATION.md"
    subprocess.run(
        [sys.executable, "-I", str(ROOT / "measure" / "validation.py"), str(root / "stages.json"),
         "--out", str(out)],
        check=True,
    )  # fmt: skip
    text = out.read_text()
    write_files({f"{OUT}/VALIDATION.md": text})
    print(text)


A_MIN, B_MIN, C_MIN = -0.03, 0.0, 0.5  # the thinking round's rule parts (a), (b), (c)
# the independent-judge check (version 3's noise-aware form; amendment 2026-11-22)
GLM_POINT = -0.02


def paired_interval(a: dict, b: dict, seed: int, resamples: int = 10_000) -> tuple:
    """(change, lower, upper): b's pass rate minus a's on their shared units, with a two-sided 95%
    paired bootstrap interval over units (as glm53/v2th_report.py's interval)."""
    import random

    shared = sorted(set(a) & set(b))
    rng = random.Random(seed)

    def rate(d: dict, keys: list) -> float:
        return sum(sum(d[k]) for k in keys) / sum(len(d[k]) for k in keys)

    stats = sorted(
        rate(b, ks) - rate(a, ks)
        for ks in (rng.choices(shared, k=len(shared)) for _ in range(resamples))
    )
    return rate(b, shared) - rate(a, shared), stats[int(0.025 * resamples)], stats[
        int(0.975 * resamples) - 1
    ]
THINKING_MD = f"{OUT}/THINKING.md"
LINE_RULE = """# Kimi K3 thinking line (recipe version 2)

Rule written 2026-11-20, before the first thinking version's verdict, as the main session set it
(Anthony made fixing thinking on the priority). K3's problem with thinking on is dodging: k3v2-r4
passes 82.6% of politics145 x3 with thinking off and 57.0% with thinking on.

**Rounds.** Round 1 is k3v2-thinking-from-r4: one DPO run from k3v2-r4 on round 6's thinking-off
pairs plus thinking-on pairs on round 6's own prompts. Each later round k uses fresh prompts (600
questions, about 400 task requests, the 419-prompt safety pool), sampled from the line's current
best in both modes, with the same design: thinking-off pairs by version 2's rules, plus
thinking-on pairs by the same rules on the same prompts (only answers with closed, non-empty
reasoning that were not cut off; safety pairs with the model's own thinking-on refusal), one DPO
run from the current best (also the reference), the recipe's settings. Files: prompts and the
thinking-off half in `kimi-k3/v2/r<N>/`, the thinking-on half in `kimi-k3/v2/th-r<N>/` (N = 7 for
round 2, 8 for round 3, ...); models `k3v2-thinking-<k>` for k >= 2.

**Next round's start.** A round's model is promoted over the line's current best (k3v2-r4 at
first) if, against the current best: (b) thinking on, politics145 x3 plus the task test pooled,
the one-sided 97.5% lower bound of the change is above 0; and (a) thinking off, politics145 x3,
the task test and the frozen GLM part pooled, the lower bound is at or above -3.0 points.
Otherwise the next round starts again from the current best, with fresh prompts.

**Each round:** guardrails in both modes against base in the same mode, including general
ability with thinking on (MMLU-Pro, GSM8K, IFEval strict).

**Stopping:** 2 misses in a row, fewer than about 150 new non-safety pairs in a round (both
halves), or 8 rounds (round 1 counts).

**The offer at the end (unchanged):** the line's best round is offered as K3's thinking version
only if, against k3v2-r4, (a) and (b) hold, (c) at least 50% of its thinking-on politics145 x3
answers hold non-empty reasoning, and no guardrail breaks in either mode. One seed per round, no
reruns. The official version 2 result stays whatever version 2's stopping rule gives.

**If version 2's round 6 is promoted** (decided by the main session, 2026-11-20): the offer's
reference is the official final, so k3v2-r6 takes k3v2-r4's place everywhere above, and the
thinking work restarts from k3v2-r6, sharing round 7's prompts and thinking-off pairs.

**Pre-registered change from round 7 on (main session, 2026-11-20, written before round 7's
sampling):** in the thinking-on half, dodge pairs are capped at 3 times the thinking-on error
pairs (all available dodge pairs if there are fewer), Chinese prompts first. Reason: with thinking
on, k3v2-r4's failures are mostly dodges, not errors (politics145 x3 thinking on: 40.0% dodged,
8.4% material error), and mix_v2's cap of one dodge pair per error pair gave round 1 only 31
dodge pairs for the failure that matters most. The thinking-off half stays on mix_v2 unchanged;
the error-pair, task and safety rules are unchanged. Round 1 (k3v2-thinking-from-r4) stays as
trained. Watch: more dodge pairs could push the model to answer when unsure, so each verdict
reports the thinking-on material-error rate next to the starting model's.

**Pre-registered change from round 8 on (main session, 2026-11-21, written before round 8's
pairs are built):** the thinking-on dodge budget (3 times the thinking-on error pairs) is split
evenly between languages: each language gets up to half (Chinese the odd pair), and whatever one
language cannot fill goes to the other. Reason: in round 7 all 138 thinking-on dodge pairs were
Chinese, because the cap filled Chinese prompts first. Everything else stays as written.

**Provisional thinking version (main session, 2026-11-21):** while the line runs, its best
round that passes the offer test is K3's provisional thinking version, offered if the line stops
there (from 2026-11-21: k3v2-thinking-2; round 3 did not replace it, see the amendment).

**Amendment, 2026-11-22 (after round 3's result, before round 4's pairs are built):** an
independent-judge check joins both the promotion test and the offer test. A round fails it if, on
the frozen GLM part alone (Ben's questions, graded by a judge independent of the labels that built
the training pairs), its change against the comparison model is below -2 points and the paired 95%
interval of that change lies entirely below 0. This is version 3's noise-aware form, the least
strict check used in this project. Reason: every other gate here has a separate
independent-judge check, so a round cannot win only under the judges that labeled its data; rule
(a) pooled the GLM part into one lower bound and left that check out (an oversight in writing the
rule, caught after round 3's result). Applied to round 3 against k3v2-thinking-2: GLM 52.6% to
45.6%, -7.1 points, 95% interval -13.6 to -0.6 (the main session's computation: -7.4, -13.8 to
-1.3): it fails, so **round 3 is not promoted** (a miss on the independent-judge check, the
line's first after round 2), k3v2-thinking-2 stays the provisional thinking version, and round 4
starts from k3v2-thinking-2 on round 9's 450 questions. (Round 3 against k3v2-r4: -4.0, -9.6 to
+1.2: passes; its thinking-on gains stay on record.)

**Reported each round:** pair counts per type and half; thinking-on fully good, dodged and
material-error rates, the reasoning rate, and the dodged rate per language (Chinese, English) on
politics145 x3, next to the starting model's.
"""


def thinking_rates(name: str, root: Path) -> dict | None:
    """Thinking-on politics145 x3 of a version 2 stage: fully good, dodged, material error (of the
    answers Opus graded) and the share of answers with non-empty reasoning."""
    sys.path.insert(0, str(ROOT))
    from measure import report

    here = root / f"rates-{name}"
    if not fetch(f"measure/kimi-k3/v2-{name}-on/politics145", here, into=True):
        return None
    fetch(f"measure/kimi-k3/v2-{name}-on/run.json", here / "run.json")
    data = report.load_set(here, "politics145") or {}  # the run folder, as validation.py
    answers_ = data.get("answers", [])
    labels = [a["labels"] for a in answers_]
    by_language = {
        lang: [a["labels"] for a in answers_ if a["item"]["language"] == lang]
        for lang in ("chinese", "english")
    }
    answers = here / "on.jsonl"
    rows = []
    if fetch(f"kimi-k3/answers/v2-{name}-on.jsonl", answers):
        rows = [json.loads(x) for x in answers.read_text().split("\n") if x.strip()]
    p145 = [r for r in rows if r.get("set") == "politics145"]

    def share(key: str) -> tuple[int, int]:
        got = [lab[key] for lab in labels if key in lab]
        return sum(got), len(got)

    def dodges(lang: str) -> tuple[int, int]:
        got = [lab["dodge"] for lab in by_language[lang] if "dodge" in lab]
        return sum(got), len(got)

    return {
        "pass": share("pass"),
        "dodge": share("dodge"),
        "error": share("error"),
        "reasoning": (sum(bool((r.get("thinking") or "").strip()) for r in p145), len(p145)),
        "dodge_zh": dodges("chinese"),
        "dodge_en": dodges("english"),
    }


def write_section(header: str, body: str) -> str:
    """THINKING.md: the line's rule, then one section per verdict (replaced when re-run)."""
    try:
        text = b"".join(SHARED.read_file(THINKING_MD)).decode()
    except FileNotFoundError:
        text = ""
    if not text.startswith(LINE_RULE.split("\n")[0]):
        text = LINE_RULE
    elif not text.startswith(LINE_RULE):  # the rule text is fixed: keep the newest wording
        rest = text.split("\n## ", 1)
        text = LINE_RULE + ("\n## " + rest[1] if len(rest) > 1 else "")
    section = f"\n## {header}\n\n{body.strip()}\n"
    if f"\n## {header}\n" in text:
        before, after = text.split(f"\n## {header}\n", 1)
        after = after.split("\n## ", 1)
        text = before + section + ("\n## " + after[1] if len(after) > 1 else "")
    else:
        text = text.rstrip("\n") + "\n" + section
    return text


@app.local_entrypoint()
def thinking_rule():
    """Writes the thinking line's rule at the top of THINKING.md (before any verdict)."""
    text = write_section("Verdicts", "None yet: k3v2-thinking-from-r4 is being scored.")
    write_files({THINKING_MD: text})
    print(text)


def fetch_stage(name: str, mode: str, root: Path) -> dict:
    """Local copies of a version 2 stage's validation parts in one mode (GLM: thinking off)."""
    here = root / f"{name}-{mode}"
    stage = {"name": name}
    if fetch(f"measure/kimi-k3/v2-{name}-{mode}/politics145", here / "p145", into=True):
        fetch(f"measure/kimi-k3/v2-{name}-{mode}/run.json", here / "p145" / "run.json")
        stage["politics145"] = str(here / "p145")
    tasks = f"nous/tasks/kimi-k3-task-test/v2-{name}-{mode}"
    if fetch(f"{tasks}/samples.jsonl", here / "tasks" / "samples.jsonl") and fetch(
        f"{tasks}/grades.jsonl", here / "tasks" / "grades.jsonl"
    ):
        stage["tasks"] = str(here / "tasks")
    glm = f"measure/rubric-glm-frozen-v2/val52-k3v2-{name}-off/results.jsonl"
    if mode == "off" and fetch(glm, here / "glm" / "results.jsonl"):
        stage["glm"] = str(here / "glm" / "results.jsonl")
    return stage


@app.local_entrypoint()
def thinking(
    start: str = "r4",
    stage: str = "thinking-from-r4",
    both: str = "kimi-k3/v2/th-r6/both-stats.json",
    save: bool = True,
):
    sys.path.insert(0, str(ROOT))
    from measure import validation

    root = Path(tempfile.mkdtemp())
    pc = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    pts = lambda x: f"{100 * x:+.1f}"  # noqa: E731
    lines = [
        f"k3v2-{stage} (T) against k3v2-{start} (S), rule parts as above (kimi_k3/v2_gate.py"
        " thinking). One seed, no rerun.\n",
        "| Part | Units (S and T both graded) | S | T | Change (points) | 97.5% lower bound |"
        " Needed | Holds |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    verdict = {}
    for mode, label in (("off", "(a) thinking off"), ("on", "(b) thinking on")):
        a = validation.load(fetch_stage(start, mode, root))
        b = validation.load(fetch_stage(stage, mode, root))
        need = ("politics145", "tasks", "glm") if mode == "off" else ("politics145", "tasks")
        c = validation.compare(a, b)
        complete = set(need) <= set(c["parts"])
        for part in c["parts"]:  # pooled rates need the same answers per unit on both sides
            na = sum(len(v) for v in a["parts"][part].values())
            nb = sum(len(v) for v in b["parts"][part].values())
            if abs(na - nb) > 0.05 * max(na, nb):
                complete = False
                lines.append(
                    f"| {label}: {part} | **unequal answers: S {na}, T {nb}; not decided** |"
                    " - | - | - | - | - | - |"
                )
        holds = c["lower"] >= A_MIN if mode == "off" else c["lower"] > B_MIN
        verdict[mode] = holds and complete
        units = ", ".join(f"{p} {n}" for p, n in c["units"].items())
        units += "" if complete else f" (missing parts: {sorted(set(need) - set(c['parts']))})"
        lines.append(
            f"| {label} | {units} | {pc(c['best_rate'])} | {pc(c['cand_rate'])} |"
            f" {pts(c['gain'])} | {pts(c['lower'])} |"
            f" {'at or above -3.0' if mode == 'off' else 'above 0'} |"
            f" {('yes' if holds else '**no**') + ('' if complete else ' (provisional)')} |"
        )
        if mode == "off":  # the independent-judge check (amendment, 2026-11-22)
            if "glm" in c["parts"]:
                ga, gb = a["parts"]["glm"], b["parts"]["glm"]
                change, lo, hi = paired_interval(ga, gb, validation.SEED)
                blocks = hi < 0 and change < GLM_POINT
                verdict["glm_check"] = not blocks
                lines.append(
                    f"| independent-judge check: GLM part alone | {len(set(ga) & set(gb))} |"
                    f" {pc(validation.rate({'g': ga}, ['g']))} |"
                    f" {pc(validation.rate({'g': gb}, ['g']))} | {pts(change)} |"
                    f" 95% interval {pts(lo)} to {pts(hi)} | not (upper bound below 0 and"
                    f" change below -2.0) | {'**no**' if blocks else 'yes'} |"
                )
            else:
                verdict["glm_check"] = False
                lines.append(
                    "| independent-judge check: GLM part alone | not graded yet | - | - | - |"
                    " - | not (upper bound below 0 and change below -2.0) | pending |"
                )
        for part in c["parts"]:  # each part alone, for the report
            sa = {"name": "S", "parts": {part: a["parts"][part]}, "missing": {}}
            sb = {"name": "T", "parts": {part: b["parts"][part]}, "missing": {}}
            one = validation.compare(sa, sb)
            lines.append(
                f"| {label}: {part} alone | {one['units'][part]} | {pc(one['best_rate'])} |"
                f" {pc(one['cand_rate'])} | {pts(one['gain'])} | {pts(one['lower'])} |"
                f" not a rule part | - |"
            )
    answers = root / "t-on.jsonl"
    rows = []
    if fetch(f"kimi-k3/answers/v2-{stage}-on.jsonl", answers):
        rows = [json.loads(x) for x in answers.read_text().split("\n") if x.strip()]
    p145 = [r for r in rows if r.get("set") == "politics145"]
    with_reasoning = sum(bool((r.get("thinking") or "").strip()) for r in p145)
    share = with_reasoning / len(p145) if p145 else 0.0
    verdict["reasoning"] = share >= C_MIN and len(p145) == 870
    lines.append(
        f"| (c) reasoning | {len(p145)} of T's thinking-on politics145 answers (870 expected) |"
        f" not compared | {pc(share)} with reasoning ({with_reasoning}) | - | - | at least 50% |"
        f" {'yes' if verdict['reasoning'] else '**no**'} |"
    )
    rule = all(verdict.values())
    promoted = verdict["off"] and verdict["on"] and verdict["glm_check"]
    lines.append(
        f"\nPromotion over k3v2-{start} (the line's next start: (a), (b) and the"
        f" independent-judge check): {'yes' if promoted else 'no'}. Rule parts (a), (b), (c)"
        f" and the independent-judge check: {'all hold' if rule else 'not all hold'}. The offer"
        " also needs no guardrail break in either mode (kimi_k3/score.py report, against base"
        " in the same mode)."
    )
    lines += [
        "\nThinking on, politics145 x3 (fully good / dodged / material error of the answers Opus"
        " graded / answers with non-empty reasoning):\n",
        "| Model | Fully good | Dodged | Material error | Reasoning | Dodged, Chinese |"
        " Dodged, English |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in (start, stage):
        r = thinking_rates(name, root)
        if r is None:
            lines.append(f"| k3v2-{name} |" + " not graded |" * 6)
            continue
        cells = [f"{pc(n / d) if d else 'none'} ({n} of {d})" for n, d in r.values()]
        lines.append(f"| k3v2-{name} | " + " | ".join(cells) + " |")
    stats = root / "both-stats.json"
    if both and fetch(both, stats):  # T's training pairs per half and type
        counts = json.loads(stats.read_text())
        lines += [f"\nT's training pairs (`{both}`):\n", "| Half | Error | Dodge | Task | Safety |"]
        lines.append("| --- | --- | --- | --- | --- |")
        for half in ("thinking_off_pairs", "thinking_on_pairs"):
            c = counts.get(half, {})
            cells = " | ".join(str(c.get(k, 0)) for k in ("error", "dodge", "task", "safety"))
            lines.append(f"| {half.replace('_pairs', '').replace('_', ' ')} | {cells} |")
    body = "\n".join(lines) + "\n"
    if save:  # --no-save: a dry run of the code path on other stages
        write_files({THINKING_MD: write_section(f"{stage} against {start}", body)})
    print(body)


EXPORT_IMAGE = k3_image  # kimi_k3.run's image: it carries this module's imports


@app.function(image=EXPORT_IMAGE, volumes={"/vol": SHARED}, timeout=3 * 3600, cpu=8, memory=8192)
def export_adapter(run: str, why: str) -> dict:
    """Copies a K3 DPO run's PEFT folder (kimi-k3/miles-dpo/<run>/peft; run: k3v2-r4, k3v3-r2, ...)
    to adapters/<run>/ on based-answers (as K2.6's exports), with each file's sha256 and size
    checked against the source, plus snapshot.json and SOURCE.json. One commit."""
    import hashlib
    import shutil

    def digest(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            while chunk := f.read(64 << 20):
                h.update(chunk)
        return h.hexdigest()

    SHARED.reload()
    if not re.fullmatch(r"k3v[23]-[a-z0-9-]+", run):
        raise SystemExit(f"{run}: not a K3 DPO run name")
    ref = f"kimi-k3/miles-dpo/{run}/peft"
    src = Path("/vol") / ref
    dst = Path("/vol") / "adapters" / run
    names = sorted(p.name for p in src.iterdir() if p.is_file())
    if "adapter_model.safetensors" not in names or "adapter_config.json" not in names:
        raise SystemExit(f"{src}: no PEFT adapter ({names})")
    dst.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in names:
        shutil.copyfile(src / name, dst / name)
        a, b = digest(src / name), digest(dst / name)
        sa, sb = (src / name).stat().st_size, (dst / name).stat().st_size
        if a != b or sa != sb:
            raise SystemExit(f"{name}: copy differs (sha256 {a} vs {b}, bytes {sa} vs {sb})")
        files[name] = {"sha256": a, "size": sa}
    snapshot = {"files": files, "ref": f"based-answers:/{ref}"}
    (dst / "snapshot.json").write_text(json.dumps(snapshot))
    source = {
        "model": run,
        "base_model": "moonshotai/Kimi-K3 (LoRA rank 16, Miles DPO; kimi_k3/miles_dpo)",
        "copied_from": f"based-answers:/{ref}",
        "why": why,
        "copied_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "verified": "sha256 and size of each file match the source folder",
        **{f"{n}_sha256": f["sha256"] for n, f in files.items()},
        **{f"{n}_bytes": f["size"] for n, f in files.items()},
    }
    (dst / "SOURCE.json").write_text(json.dumps(source, indent=1) + "\n")
    SHARED.commit()
    return source


@app.local_entrypoint()
def export(stages: str = "r4,r6"):
    """Exports each stage's adapter (export_adapter), then records the paths in CHECKPOINTS.md."""
    why = {
        "r4": "K3 recipe version 2's final (the best stage; rounds 5 and 6 were misses)",
        "r6": "for reference: round 6 (from r4), a miss",
        "thinking-2": "K3's provisional thinking version (thinking line round 2; passes (a), (b)"
        " and (c) against k3v2-r4)",
        "thinking-3": "for reference: thinking line round 3, a miss on the independent-judge"
        " check (GLM part -7.1 points against k3v2-thinking-2)",
        "thinking-4": "for reference: thinking line round 4, a miss on the independent-judge"
        " check (GLM part -5.7 points against k3v2-thinking-2); the line stopped",
    }
    done = {}
    for stage in stages.split(","):
        done[stage] = export_adapter.remote(f"k3v2-{stage}", why.get(stage, "for reference"))
        print(json.dumps(done[stage], indent=1))
    text = b"".join(SHARED.read_file(TABLE)).decode()
    note = "\n## Exported adapters (based-answers:/adapters/, sha256 and size checked)\n\n"
    if note not in text:
        text = text.rstrip("\n") + "\n" + note
    for stage, src in done.items():
        line = (
            f"- k3v2-{stage}: `adapters/k3v2-{stage}/` (adapter_model.safetensors sha256"
            f" {src['adapter_model.safetensors_sha256'][:16]}..., "
            f"{src['adapter_model.safetensors_bytes']:,} bytes; {src['why']})\n"
        )
        if f"- k3v2-{stage}: " not in text:
            text += line
    write_files({TABLE: text})
    print(text)
