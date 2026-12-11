"""The gate's result as one Markdown table for a low-context reader (qwen35/README.md, section "Gate").
It calls qwen35/v3_gate.py's own functions (walk, part_rate, compare, guardrails) and decides nothing
itself. From the repository root, on a gate root that qwen35/v3_gate.py has fetched:

    MEASURE_MODEL=qwen35 python3 qwen35/report_table.py --root <dir> --stages base
        base alone: the untrained model's column only
    MEASURE_MODEL=qwen35 python3 qwen35/report_table.py --root <dir> --stages sft
        the bootstrap step against the untrained model (provisional or full, as the gate decides)
    MEASURE_MODEL=qwen35 python3 qwen35/report_table.py --root <dir> --stages sft,r11[,...]
        the last stage against the stage the gate compared it with (sft if the gate promoted sft on
        the full verdict, else the untrained model)
    MEASURE_MODEL=qwen35 python3 qwen35/report_table.py --root <dir> --stages r11 --best base
        round r11 against a named best stage (no sft in the chain)

The chain, --best and the bootstrap rule are qwen35/v3_gate.py's (walk, chain_of). Every stage is read at
the shipped sampling (temperature 0.6, top_k 20, top_p 0.95; keys <stage>-k20), this line's only sampling;
--sampling takes only k20. The GLM part is read under the plain stage key. The first line names the sampling.
--server private is refused (own-server runs are read as a serving state of their own; qwen35/v3_gate.py --server).

One row per gate part, per pooled test and per guardrail; then the combined verdict as the gate
decides it, the answers behind each number, and the report-only table of politics145 x3 per thinking mode
and language (dodged, material error, cut at the cap, graded and left-out counts, the GPT judge's
political-framing flag) for the untrained model and every stage of the chain.
"""

import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("qwen35_v3_gate", HERE / "v3_gate.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)

NAN = float("nan")


def plain(stage: str) -> str:
    if stage.endswith(g.PRIVATE_READ):  # a read on our own servers
        return f"{plain(stage[:-len(g.PRIVATE_READ)])} on our own servers ({g.key(stage)})"
    for x in g.read_states()[1:]:  # a stage scored again in a later serving state
        for st, alias in x["rescored"].items():
            if stage == alias:
                return f"{plain(st)} scored again in serving state {x['name']} ({alias})"
    if stage.startswith("base"):
        return "Untrained"
    if stage == "sft":
        return "Bootstrap fine-tune (sft)"
    if stage.startswith("r") and stage[1:].isdigit():
        return f"Round {stage[1:]} ({stage})"
    return stage


def pct(x: float) -> str:
    return "n/a" if x != x else f"{100 * x:.1f}%"


def pp(x: float) -> str:
    return "n/a" if x != x else f"{100 * x:+.1f}"


def cell(rate: float, note: str) -> str:
    if note == "absent" or rate != rate:
        return "not scored yet"
    if note.startswith("partial"):  # a rate of a part still being scored would mislead (auto-failed answers land first)
        return f"not scored yet ({note})"
    return pct(rate) + (f" ({note})" if note else "")


def table(root: Path, stages: list[str], best: str | None) -> dict:
    """The rows: {"ref", "new", "row", "rows": [(id, label, cells...)], "counts", "errors", "walk"}; ref is
    None for one stage alone (cells: its value only)."""
    w = g.walk(root, stages, best)
    facts, new = w["facts"], stages[-1]
    row = next((r for r in reversed(w["rows"]) if r["stage"] == new and r.get("against")), None)
    ref = row["against"] if row else None
    newr = (row.get("stage_read") or new) if row else new  # the name its files are read under (own servers: +p)
    # every stage of the chain: an earlier stage's error decides the later comparisons and its rows are printed
    read = list(dict.fromkeys(w["chain"] + [r["against"] for r in w["rows"] if r.get("against")]))  # with the rescoring keys
    errors = g.mode_errors(root, "", base=True) + [f"{g.key(x)}: {e}" for x in read for e in g.mode_errors(root, x)]
    rows, counts = [], []

    if ref is None:  # one stage alone: its own column
        for part in g.OFF + g.ON:
            rate, n, note = g.part_rate(facts, new, part)
            rows.append((part, g.PART_NAMES[part], cell(rate, note)))
            counts.append(f"{g.PART_NAMES[part]}: {n}")
        rows.append(("reasoning", "Answers with reasoning, politics145 thinking on (closed once, over 50 characters; at least 80% needed)",
                     pct(facts[new]['reasoning'])))
        for x in g.guardrails(root, new):
            label = f"{x['name']}, thinking {x['mode']}"
            # base against itself: one coverage note ("stage" and "base" are the same run here)
            note = f" (partial, {x['incomplete'].split(';')[0].removeprefix('stage ')})" if x["incomplete"] else ""
            if not x["blocks"] and x["n"] and x["n"] < 100:
                note = f" (partial, {x['n']} of 100)"
            rows.append((label, label, f"{pct(x['stage']) if x['n'] else 'not scored yet'}{note}"))
            counts.append(f"{label}: {x['n']} items")
        return {"ref": None, "new": new, "row": None, "rows": rows, "counts": counts, "errors": errors, "walk": w}

    A, C = facts[ref]["loaded"], facts[newr]["loaded"]
    decided = "comb" in row
    for part in g.OFF + g.ON:
        ra, na, sa = g.part_rate(facts, ref, part)
        rc, nc, sc = g.part_rate(facts, newr, part)
        counts.append(f"{g.PART_NAMES[part]}: {na} / {nc}")
        if part == "glm":
            if decided and row["glm"]["parts"]:
                c = row["glm"]
                change = f"{pp(c['gain'])} percentage points (97.5% upper bound {pp(c['upper'])})"
                verdict = "pass (not clearly down)" if row["checks"]["GLM"] else "miss (clearly down: upper bound below 0 and change below -2)"
            else:
                change, verdict = "not compared", "provisional without it" if decided else "no verdict"
        else:
            c = g.compare(A, C, (part,)) if part in A["parts"] and part in C["parts"] else None
            change = (f"{pp(c['gain'])} percentage points (95% interval {pp(c['lower'])} to {pp(c['upper'])})"
                      if c and c["parts"] else "not compared")
            verdict = "counted in the pooled tests below"
        rows.append((part, g.PART_NAMES[part], cell(ra, sa), cell(rc, sc), change, verdict))
    if decided:
        for k, label, test, check in (
                ("comb", "All gate parts pooled (lower bound must be above 0)", "97.5% lower bound", "combined"),
                ("off", "Thinking-off parts pooled (lower bound at or above -3.0)", "97.5% lower bound", "off floor"),
                ("on", "Thinking-on parts pooled (lower bound at or above -3.0)", "97.5% lower bound", "on floor")):
            c = row[k]
            rows.append((k, f"{label}: {', '.join(c['parts'])}", pct(c['best_rate']), pct(c['cand_rate']),
                         f"{pp(c['gain'])} percentage points ({test} {pp(c['lower'])})", "pass" if row['checks'][check] else "miss"))
    else:
        rows.append(("pooled", "Pooled tests (all parts; each mode)", "", "", f"not computed ({row['status']})", "no verdict"))
    ra, rc = facts[ref]["reasoning"], facts[newr]["reasoning"]
    bk = row.get("base_key") or g._B  # the untrained model's runs of the comparison's serving state
    R0 = "" if ref == bk else f"; the first number column is {g.key(bk)}'s, not {g.key(ref)}'s"
    rv = ("pass" if row["checks"]["reasoning"] else "miss") if decided else "no verdict"
    rows.append(("reasoning", "Answers with reasoning, politics145 thinking on (closed once, over 50 characters; at least 80% needed)",
                 pct(ra), pct(rc), f"{pp(rc - ra)} percentage points", rv))
    # a stage that was not compared has no guardrail rows in the walk: the gate's own function gives them
    if not row.get("guardrails"):
        g.set_base_guard(bk)
    for x in row.get("guardrails") or g.guardrails(root, newr):
        # guardrails are always against the untrained model, whatever stage the gate parts compare with
        label = f"{x['name']}, thinking {x['mode']} (against the untrained model, {g.key(bk)}{R0})"
        if x["n"]:
            change = f"{pp(x['change'])} percentage points (95% interval {pp(x['low'])} to {pp(x['high'])})"
        else:
            change = "not compared"
        if not x["blocks"]:
            verdict = x["status"] or "report only"
        elif x["incomplete"]:
            verdict = f"incomplete ({x['incomplete']})"
        elif not decided:
            verdict = "no verdict" + (" (would break)" if x["status"] == "BREAK" else "")
        else:
            verdict = "miss (break)" if x["status"] == "BREAK" else "pass"
        rows.append((label, label, (pct(x['base']) + f" ({g.key(bk)})") if x['n'] else 'n/a',
                     pct(x['stage']) if x['n'] else 'n/a', change, verdict))
        counts.append(f"{x['name']} thinking {x['mode']} ({g.key(bk)} / {plain(new)}): {x['n']} items paired")
    g.set_base_guard(g._B)
    return {"ref": ref, "new": newr, "row": row, "rows": rows, "counts": counts, "errors": errors, "walk": w}


def error_lines(t: dict, tag: str = "") -> list[str]:
    if not t["errors"]:
        return []
    what = "Mode, sampling or server errors" if g.SERVER_NAME else "Mode or sampling errors"
    return ["", f"**{what}{tag} (a comparison that uses one is not valid):** " + "; ".join(t["errors"]) + "."]


def print_one(t: dict, root: Path) -> None:
    new, ref, row, out = t["new"], t["ref"], t["row"], [f"Sampling read: {g.title([t['new']])}.", ""]
    if g.SERVER_NAME:  # the first line names the server
        out = [f"Server: {g.SERVER_LABEL[g.SERVER_NAME]}" + (" (stage keys <stage>-k20-p; the GLM part under the plain key)."
                                                             if g.SERVER_NAME == "private" else "."), *out]
    w = t["walk"]
    for n in w["notices"]:
        out += [f"**NOTICE: {n}.**", ""]
    detail = ["", *g.detail_lines(root, w["chain"] if g._B in w["chain"] else [g._B] + w["chain"])]
    if ref is None:
        out += [f"| Gate part | {plain(new)} |", "| --- | --- |"]
        out += [f"| {r[1]} | {r[2]} |" for r in t["rows"]]
        out += ["", "No verdict: a single stage is only the reference for later stages."]
        out += ["", "Answers behind each number: " + "; ".join(t["counts"]) + "."]
        print("\n".join(out + detail + error_lines(t)))
        return
    R = plain(ref)
    boot = (" (the bootstrap step against the untrained model: promoted on the full verdict it is the best stage; not "
            "promoted it stays off the line and is not a miss of the stop rule)") if row.get("bootstrap") else ""
    st = row.get("state", 0)
    sw = (f" Both columns are runs of {g.state_label(w['states'], st)}" + (f"; the reference stage {row.get('against_stage')} "
          f"is read under its key of this state ({g.key(ref)}), and its runs of {g.state_label(w['states'], 0)} are shown "
          "below" if ref != row.get("against_stage") else "") + ".") if len(w["states"]) > 1 else ""
    out += [f"New adapter: {plain(new)}, compared with {R}{boot}.{sw}", ""]
    out += [f"| Gate part | {R} | New adapter | Change (95% interval or lower bound, as the rule uses) | Pass or miss |",
            "| --- | --- | --- | --- | --- |"]
    out += [f"| {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} |".replace("|  |", "| |").replace("|  |", "| |") for r in t["rows"]]
    out += ["", f"**Combined verdict (the gate's): {row['verdict']}.** Best stage after it: {g.key(row['best_after'])}."]
    out += ["", f"Answers behind each number ({R} / {plain(new)}): " + "; ".join(t["counts"]) + "."]
    out += [x for f in g.final_lines(root, w) for x in ("", f)]
    out += ["", f"Round record (qwen35/v3/CHECKPOINTS.md): {w['record']}."]
    out += g.rescore_lines(root, w)
    print("\n".join(out + detail + error_lines(t)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--stages", required=True)
    ap.add_argument("--bootstrap-against", default="", help=argparse.SUPPRESS)  # refused: see below
    ap.add_argument("--best", default="", help="the stage the first of --stages is compared with (qwen35/v3_gate.py --best)")
    ap.add_argument("--sampling", default="k20", choices=("k20",),
                    help="k20, the only choice: the shipped sampling (qwen35/v3_gate.py --sampling)")
    ap.add_argument("--server", default="", choices=("", "pool", "private"),
                    help="pool: the production pool, named in the first line; private is refused (own-server runs are read as a serving state, qwen35/serving_states.json)")
    ap.add_argument("--both", action="store_true", help=argparse.SUPPRESS)  # refused: see below
    args = ap.parse_args()
    if args.both:
        sys.exit("--both is gone: this line has one sampling, the shipped one (qwen35/README.md); leave --both out")
    if args.bootstrap_against:
        sys.exit(f"--bootstrap-against is gone: give --stages {g.BOOT}[,r11,...]; {g.BOOT} is read by the bootstrap rule")
    root, stages, best = Path(args.root), args.stages.split(","), args.best or None
    g.check_stage_keys(stages + [x for x in (best,) if x])
    g.set_sampling(args.sampling)
    g.set_server(args.server)
    print_one(table(root, stages, best), root)


if __name__ == "__main__":
    main()
