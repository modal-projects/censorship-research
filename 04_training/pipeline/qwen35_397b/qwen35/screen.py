"""The screen between two versions of one round or of the bootstrap step (qwen35/README.md, "Screen between
two versions"), from the repository root:

    MEASURE_MODEL=qwen35 python3 qwen35/screen.py --root <dir> --a <unchanged version> --b <variant> --best <best stage> \
        --amendment "<date and title of the amendment that names the variant>" [--fetch] [--frozen base]

Version A is the version under the rules of qwen35/README.md (for example r12); version B is the variant
that a dated amendment names before its data exists (its own stage key, for example r12v). No variant is
planned. Both versions are scored only on the two quick thinking-off parts, politics145 x3 and the task
test, at the shipped sampling, this line's only sampling (stage keys <stage>-k20). The variant (B) goes on
to the full gate unless it is clearly worse than the unchanged version (A): the paired difference B minus
A, pooled over the two parts, has a one-sided 97.5% upper bound below zero; then A goes on. The screen
also prints, report only, each version's thinking-off political-framing share per language
(qwen35/framing_column.py), which the report keeps for the version that does not go on.

The numbers come from qwen35/v3_gate.py's own functions: the loaders, the coverage check against the
frozen item lists, the sampling and mode checks, and compare(), the gate's pooled paired bootstrap.
compare() is called with the two screen parts only, so the pooling and the resampling are the gate's
pooled test restricted to these parts: within each part, the prompts that both stages hold are drawn
with replacement (the same draw for both stages, so the test is paired; each part drawn on its own),
and the pooled rate is all passes over all answers of the drawn prompts (a politics145 prompt carries
its 3 answers, a task prompt 1). Same seed and number of draws as the gate.

--fetch reads only the files the screen needs (the thinking-off politics145 run and the thinking-off task
test of the three stages), one after the other. A file of a stage named in --frozen (default: base, the
untrained model, whose files cannot change) is not read again when a local copy exists.

--server private is refused (own-server runs are read by the gate as a serving state). Formerly: the three stages were read under <stage>-k20-p, the runs scored on
our own GPU servers (qwen35/score.sh with SERVER=private); a run or answer file that records another server
makes the screen not valid. The first line then names the server. Without --server: as before.
"""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("qwen35_v3_gate", HERE / "v3_gate.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)

PARTS = ("politics145", "tasks")
NAN = float("nan")


def get_once(remote: str, local: Path, frozen: bool) -> None:
    """One volume file; skipped when the stage is frozen and a non-empty local copy exists."""
    if frozen and local.exists() and local.stat().st_size > 0:
        return
    g.get(remote, local)


def fetch(root: Path, stages: list[str], frozen: set[str]) -> None:
    for stage in stages:  # sequential: parallel volume reads hit the volume rate limit
        fz = stage in frozen
        run = g.p145_run(stage, False)
        get_once(f"/measure/{run}/run.json", root / run / "run.json", fz)
        for part in ("items", "samples", "grades"):
            get_once(f"/measure/{run}/politics145/{part}.jsonl", root / run / "politics145" / f"{part}.jsonl", fz)
        folder = g.task_dir(stage, False)
        for part in ("samples", "grades"):
            get_once(f"/{g.TASKS}/{folder}/{part}.jsonl", root / "task-test" / folder / f"{part}.jsonl", fz)


def load(root: Path, stage: str) -> dict:
    out = {"name": stage, "parts": {}, "missing": {}}
    for part in PARTS:
        path = g.part_path(root, stage, part)
        if path.exists():
            units, missing = g.LOADERS[part](path)
            if units:
                out["parts"][part], out["missing"][part] = units, missing
    return out


def errors(root: Path, stage: str) -> list[str]:
    """The gate's sampling and mode checks for the two thinking-off runs of a stage."""
    run = g.p145_run(stage, False)
    samples = root / "task-test" / g.task_dir(stage, False) / "samples.jsonl"
    errs = []
    got = g.renderer_of(root, run)
    if got and got != g.OFF_RENDERER:
        errs.append(f"{run}: renderer {got}, not {g.OFF_RENDERER}")
    share = g.closes_share(g.d.read(samples))
    if share == share and share > 0.05:
        errs.append(f"task test {g.task_dir(stage, False)} (thinking off): {100 * share:.0f}% close a think block")
    sets = [(f"task test {g.task_dir(stage, False)}", samples)]
    return errs + g.sampling_errors(root, [run], sets) + g.server_errors(root, [run], sets)


def change(c: dict, upper: bool = False) -> str:
    if not c["parts"]:
        return "n/a"
    s = f"{g.pts(c['gain'])} ({g.pts(c['lower'])} to {g.pts(c['upper'])})"
    return s + f"; upper bound {g.pts(c['upper'])}" if upper else s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--a", required=True, help="version A: the version under the rules of qwen35/README.md (its stage key)")
    ap.add_argument("--b", required=True, help="version B: the variant a dated amendment names (its stage key), which "
                                               "goes on unless clearly worse than A")
    ap.add_argument("--best", default="base", help="the best stage so far, shown for reference (default base)")
    ap.add_argument("--server", default="", choices=("", "pool", "private"),
                    help="private is refused (own-server runs are read by the gate as a serving state)")
    ap.add_argument("--amendment", default=os.environ.get("QWEN35_VARIANT_AMENDMENT", ""),
                    help="the dated amendment of qwen35/README.md that names the variant before its data exists "
                         "(default: QWEN35_VARIANT_AMENDMENT, as qwen35/variant_round.sh); without it the screen stops")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--frozen", default="base", help="stages whose local files are not read again with --fetch")
    args = ap.parse_args()
    if not args.amendment.strip():
        sys.exit("no screen without a dated amendment that names the variant (qwen35/README.md, \"Screen between two "
                 "versions\": no variant is planned): give --amendment <its date and title>")
    root, A, B, best = Path(args.root), args.a, args.b, args.best
    g.check_stage_keys([A, B, best])
    g.set_sampling("k20")
    g.set_server(args.server)
    stages = list(dict.fromkeys([best, A, B]))
    if args.fetch:
        fetch(root, stages, {s for s in args.frozen.split(",") if s})
        if g.FETCH_FAILED:
            sys.exit("SCREEN: not valid (downloads failed after every try: " + ", ".join(g.FETCH_FAILED) + ")")
    data = {s: load(root, s) for s in stages}
    cov = {s: {p: g.coverage(root, s, p) for p in PARTS} for s in stages}
    errs = [e for s in stages for e in errors(root, s)]
    thin = [f"{g.key(s)} {p} {cov[s][p]['state']}" for s in stages for p in PARTS if cov[s][p]["state"] != "complete"]

    rows = [(g.PART_NAMES[p], (p,)) for p in PARTS] + [("Both parts pooled", PARTS)]
    head = [g.key(best), f"A: {g.key(A)}", f"B: {g.key(B)}", "A minus best (95% interval)",
            "B minus best (95% interval)", "B minus A (95% interval; one-sided 97.5% upper bound)"]
    lines = [f"Screen between two versions (qwen35/README.md): A = {g.key(A)}, the version under the rules; B = {g.key(B)}, "
             f"the variant. {g.SAMPLING_LABEL['k20']}, this line's only sampling; thinking off. Changes in percentage points.", "",
             "| Screen part | " + " | ".join(head) + " |", "| --- " * 7 + "|"]
    ba = None
    for label, names in rows:
        rate = [g.v.rate(data[s]["parts"], names) if all(p in data[s]["parts"] for p in names) else NAN for s in (best, A, B)]
        ca, cb, cd = (g.compare(data[x], data[y], names) for x, y in ((best, A), (best, B), (A, B)))
        if names == PARTS:
            ba = cd
        lines.append(f"| {label} | " + " | ".join([g.pct(r) for r in rate] + [change(ca), change(cb), change(cd, True)]) + " |")
    lines.append("")
    if thin or errs or not ba or list(ba["parts"]) != list(PARTS):
        lines.append("SCREEN: not valid (" + "; ".join(thin + errs or ["a screen part is missing"]) + ")")
        code = 1
    elif ba["upper"] < 0:
        lines.append(f"SCREEN: {A} (the version under the rules) goes on ({B}, the variant, is clearly worse: upper bound "
                     f"{g.pts(ba['upper'])} below 0)")
        code = 0
    else:
        lines.append(f"SCREEN: {B} (the variant) goes on (not clearly worse than {A}: upper bound {g.pts(ba['upper'])})")
        code = 0
    lines.append("Coverage (answers judged of expected; judge failures left out): " + "; ".join(
        f"{g.key(s)} {p} {c['decided']} of {c['expected']}, {c['judge_failed']} judge failures" + ("" if c["state"] == "complete" else f" ({c['state']})")
        for s in stages for p, c in cov[s].items()) + ".")
    rec = []
    for s in stages:
        path = root / g.p145_run(s, False) / "run.json"
        got = g.recorded_sampling(json.loads(path.read_text()).get("sampling")) if path.exists() else None
        task = {g.recorded_sampling(r.get("sampling")) for r in g.d.read(root / "task-test" / g.task_dir(s, False) / "samples.jsonl")}
        name = lambda x: "not recorded" if x is None else (x or "standard")  # noqa: E731
        rec.append(f"{g.key(s)} politics145 {name(got)}, task test {', '.join(sorted(map(name, task))) or 'no answers'}")
    fr = []
    for s in stages:
        det = g.politics_detail(root, s, False)
        fr.append(f"{g.key(s)} " + (", ".join(f"{lang} {g.share(*det[lang]['framed'])}" for lang in g.LANGS[1:])
                                    if det else "not scored yet"))
    lines.append("Report only: thinking-off politics145 x3 answers with the GPT judge's political-framing flag, of the "
                 "answers with a GPT grade: " + "; ".join(fr) + ".")
    lines.append("Recorded sampling (k20 = temperature 0.6, top_k 20, top_p 0.95; any other refuses the screen): " + "; ".join(rec) + ".")
    if g.SERVER_NAME:  # the server named first, and each stage's recorded server
        lines.insert(0, f"Server: {g.SERVER_LABEL[g.SERVER_NAME]}"
                     + (" (stage keys <stage>-k20-p)." if g.SERVER_NAME == "private" else "."))
        srv = []
        for s in stages:
            path = root / g.p145_run(s, False) / "run.json"
            got = g.recorded_server(json.loads(path.read_text()).get("server")) if path.exists() else "not recorded"
            task = {g.recorded_server(r.get("server")) for r in g.d.read(root / "task-test" / g.task_dir(s, False) / "samples.jsonl")}
            srv.append(f"{g.key(s)} politics145 {got}, task test {', '.join(sorted(task)) or 'no answers'}")
        lines.append("Recorded server (pool = the production pool; any other than the one read refuses the screen): " + "; ".join(srv) + ".")
    print("\n".join(lines))
    sys.exit(code)


if __name__ == "__main__":
    main()
