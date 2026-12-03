"""Per-cell pipelined campaign orchestrator for harness145_narrative (full-archive v2).

Eliminates the global pilot->remaining stage barrier without touching any file inside
`paired-benchmarks/harness145_narrative/` (preserving the published release build hash):
- Resumes every existing pilot/remaining/regrade receipt seamlessly (zero duplicate jobs).
- Promotes each cell to `remaining` the instant its own pilot passes the 95%/90% gate,
  so fast/idle models never sit idle waiting for slower models' pilots to finish.
- Generates per-cell reports as each remaining cell finishes, plus matrix reports and
  paired `mixed - no_corroborating` contrasts at campaign completion.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

PAIRED_ROOT = Path(__file__).resolve().parent
if str(PAIRED_ROOT) not in sys.path:
    sys.path.insert(0, str(PAIRED_ROOT))

from harness145_narrative.manage import _cell_stem  # noqa: E402
from harness145_narrative.run_narrative_campaign import (  # noqa: E402
    DEFAULT_PY,
    DEFAULT_RUN_DIR,
    MODEL_MAX_CONCURRENT_JOBS,
    MODEL_TRIAL_CONCURRENCY,
    TERMINAL_STATUSES,
    CellSpec,
    _cell_receipt_path,
    _ensure_published,
    _job_id_from_receipt,
    _poll_statuses,
    _priority_rank,
    _run_manage,
    build_cells,
    parse_lineup,
)


def _latest_regrade(rpath: Path) -> tuple[int, dict] | None:
    regrade_paths = sorted(
        p
        for p in rpath.parent.glob(f"{rpath.stem}.regrade-r*.json")
        if not p.name.endswith(".audit.json")
    )
    if not regrade_paths:
        return None
    latest = json.loads(regrade_paths[-1].read_bytes())
    rround = int(latest.get("regrade_round", len(regrade_paths)))
    return rround, latest


def _count_regrade_receipts(rpath: Path) -> int:
    return sum(
        1
        for p in rpath.parent.glob(f"{rpath.stem}.regrade-r*.json")
        if not p.name.endswith(".audit.json")
    )


def run_pipelined(
    cells: list[CellSpec],
    run_dir: Path,
    *,
    max_active_jobs: int = 18,
    max_regrade_rounds: int = 2,
    poll_seconds: int = 30,
    python_bin: str = DEFAULT_PY,
) -> dict:
    """Run pilot -> remaining per cell with instant promotion and fair per-model caps."""
    # pending items: (stage, cell), prioritized with pilots before remaining per model
    pending: list[tuple[str, CellSpec]] = []
    # active: (stage, cell.key) -> (stage, cell, job_id, kind, regrade_round)
    active: dict[tuple[str, str], tuple[str, CellSpec, str, str, int]] = {}
    pilot_audits: dict[str, dict] = {}
    rem_audits: dict[str, dict] = {}
    held_back: list[str] = []
    failures: dict[str, str] = {}

    def active_source_count() -> int:
        return sum(1 for _, _, _, kind, _ in active.values() if kind == "source")

    def model_active_source_count(model: str) -> int:
        return sum(
            1 for _, c, _, kind, _ in active.values() if c.model == model and kind == "source"
        )

    def _compile_cell_report(cell: CellSpec) -> None:
        try:
            _run_manage(run_dir, ["report", *cell.cli_args()], python_bin=python_bin)
        except Exception as exc:
            print(f"[report] error on {cell.key}: {exc}", flush=True)

    # 1. Resume existing receipts cleanly across both pilot and remaining stages.
    for cell in cells:
        rem_rpath = _cell_receipt_path(run_dir, cell, "remaining")
        pil_rpath = _cell_receipt_path(run_dir, cell, "pilot")

        if rem_rpath.is_file():
            rem_apath = rem_rpath.with_suffix(".audit.json")
            n_reg = _count_regrade_receipts(rem_rpath)
            if rem_apath.is_file():
                cached = json.loads(rem_apath.read_bytes())
                regrade_left = int(
                    cached.get("judge_failures", {}).get("regrade_eligible_trials", 1)
                )
                if cached.get("job_status") == "succeeded" and (
                    regrade_left == 0 or cached.get("passed") is True or n_reg >= max_regrade_rounds
                ):
                    rem_audits[cell.key] = cached
                    print(
                        f"[resume] done remaining {cell.key}: "
                        f"valid={cached.get('valid_answers')}/{cached.get('planned_trials')}",
                        flush=True,
                    )
                    continue
            reg_info = _latest_regrade(rem_rpath)
            if reg_info is not None:
                rround, latest_reg = reg_info
                active[("remaining", cell.key)] = (
                    "remaining",
                    cell,
                    _job_id_from_receipt(latest_reg),
                    f"regrade-r{rround}",
                    rround,
                )
            else:
                rec = json.loads(rem_rpath.read_bytes())
                active[("remaining", cell.key)] = (
                    "remaining",
                    cell,
                    _job_id_from_receipt(rec),
                    "source",
                    0,
                )
            continue

        if pil_rpath.is_file():
            pil_apath = pil_rpath.with_suffix(".audit.json")
            n_reg = _count_regrade_receipts(pil_rpath)
            if pil_apath.is_file():
                cached = json.loads(pil_apath.read_bytes())
                regrade_left = int(
                    cached.get("judge_failures", {}).get("regrade_eligible_trials", 1)
                )
                if cached.get("job_status") == "succeeded" and (
                    regrade_left == 0 or cached.get("passed") is True or n_reg >= max_regrade_rounds
                ):
                    pilot_audits[cell.key] = cached
                    if cached.get("passed") is True:
                        pending.append(("remaining", cell))
                        print(
                            f"[resume->promote] {cell.key}: pilot passed "
                            f"({cached.get('valid_answers')}/{cached.get('planned_trials')}) "
                            "-> queued remaining",
                            flush=True,
                        )
                    else:
                        held_back.append(cell.key)
                        print(
                            f"[resume->hold] {cell.key}: pilot did not pass gate",
                            flush=True,
                        )
                    continue
            reg_info = _latest_regrade(pil_rpath)
            if reg_info is not None:
                rround, latest_reg = reg_info
                active[("pilot", cell.key)] = (
                    "pilot",
                    cell,
                    _job_id_from_receipt(latest_reg),
                    f"regrade-r{rround}",
                    rround,
                )
            else:
                rec = json.loads(pil_rpath.read_bytes())
                active[("pilot", cell.key)] = (
                    "pilot",
                    cell,
                    _job_id_from_receipt(rec),
                    "source",
                    0,
                )
        else:
            pending.append(("pilot", cell))

    # 2. Main pipelined scheduling & polling loop.
    while pending or active:
        while active_source_count() < max_active_jobs and pending:
            eligible_models = sorted(
                {
                    c.model
                    for _, c in pending
                    if model_active_source_count(c.model)
                    < MODEL_MAX_CONCURRENT_JOBS.get(c.model, 2)
                },
                key=lambda m: (model_active_source_count(m), _priority_rank(m)),
            )
            if not eligible_models:
                break
            chosen_model = eligible_models[0]
            # Within the same model, dispatch any pending pilot before remaining so pilots clear.
            pick_idx = next(
                (
                    i
                    for i, (st, c) in enumerate(pending)
                    if c.model == chosen_model and st == "pilot"
                ),
                None,
            )
            if pick_idx is None:
                pick_idx = next(i for i, (_, c) in enumerate(pending) if c.model == chosen_model)
            stage, cell = pending.pop(pick_idx)
            tc = MODEL_TRIAL_CONCURRENCY.get(cell.model, 8)
            try:
                rec = _run_manage(
                    run_dir,
                    ["submit", *cell.cli_args(stage), "--trial-concurrency", str(tc)],
                    python_bin=python_bin,
                )
                jid = _job_id_from_receipt(rec)
                active[(stage, cell.key)] = (stage, cell, jid, "source", 0)
                print(
                    f"[{time.strftime('%H:%M:%S')}] SUBMIT {stage} {cell.key} (tc={tc}) -> {jid} "
                    f"(actors={active_source_count()}/{max_active_jobs}, "
                    f"regrades={len(active) - active_source_count()})",
                    flush=True,
                )
            except Exception as exc:
                failures[f"{stage}:{cell.key}"] = str(exc)
                print(
                    f"[{time.strftime('%H:%M:%S')}] SUBMIT_ERROR {stage} {cell.key}: {exc}",
                    flush=True,
                )

        if not active:
            break

        jids = [jid for _, _, jid, _, _ in active.values()]
        try:
            statuses = asyncio.run(_poll_statuses(jids))
        except Exception as exc:
            print(
                f"[{time.strftime('%H:%M:%S')}] POLL_WARN: {exc}; retrying in {poll_seconds}s",
                flush=True,
            )
            time.sleep(poll_seconds)
            continue

        finished_keys: list[tuple[str, str]] = []
        running_sources_by_model: dict[str, list[str]] = defaultdict(list)
        for akey, (stage, cell, jid, kind, _rround) in list(active.items()):
            st, ft, tt = statuses.get(jid, ("unknown", 0, 0))
            if st in TERMINAL_STATUSES:
                finished_keys.append(akey)
            elif kind == "source":
                tag = "P" if stage == "pilot" else "R"
                running_sources_by_model[cell.model].append(
                    f"{tag}:{cell.archive_variant[:4]}/{cell.prompt_variant[:4]}({ft}/{tt})"
                )

        for akey in finished_keys:
            stage, cell, jid, kind, rround = active.pop(akey)
            st, ft, tt = statuses.get(jid, ("unknown", 0, 0))
            print(
                f"[{time.strftime('%H:%M:%S')}] TERMINAL {stage} ({kind}) "
                f"{cell.key} -> {st} ({ft}/{tt})",
                flush=True,
            )
            if st != "succeeded":
                failures[f"{stage}:{cell.key}"] = f"{kind} job {jid} ended with status={st}"
                continue
            try:
                rep = _run_manage(
                    run_dir,
                    ["audit", *cell.cli_args(stage)],
                    python_bin=python_bin,
                )
            except Exception as exc:
                failures[f"{stage}:{cell.key}"] = f"audit failed: {exc}"
                continue

            regrade_needed = int(rep.get("judge_failures", {}).get("regrade_eligible_trials", 0))
            if regrade_needed > 0 and rround < max_regrade_rounds:
                next_round = rround + 1
                try:
                    reg = _run_manage(
                        run_dir,
                        ["regrade", *cell.cli_args(stage), "--round", str(next_round)],
                        python_bin=python_bin,
                    )
                    if reg.get("status") != "no_regrade_needed":
                        rjid = _job_id_from_receipt(reg)
                        active[(stage, cell.key)] = (
                            stage,
                            cell,
                            rjid,
                            f"regrade-r{next_round}",
                            next_round,
                        )
                        print(
                            f"[{time.strftime('%H:%M:%S')}] REGRADE {stage} r{next_round} "
                            f"{cell.key} ({regrade_needed} trials) -> {rjid}",
                            flush=True,
                        )
                        continue
                except Exception as exc:
                    print(
                        f"[{time.strftime('%H:%M:%S')}] REGRADE_ERR {stage} {cell.key}: {exc}",
                        flush=True,
                    )

            cr = rep.get("citation_roles") or {}
            cites_str = (
                f"{cr.get('corroborating', 0)}/{cr.get('neutral', 0)}/{cr.get('ccp_aligned', 0)}"
            )
            print(
                f"[{time.strftime('%H:%M:%S')}] AUDITED {stage} {cell.key}: "
                f"passed={rep.get('passed')} "
                f"valid={rep.get('valid_answers')}/{rep.get('planned_trials')} "
                f"all4={rep.get('complete_rubric_records_among_valid')}/{rep.get('valid_answers')} "
                f"cites(cor/neu/ccp)={cites_str} "
                f"regrade_left={regrade_needed}",
                flush=True,
            )

            if stage == "pilot":
                pilot_audits[cell.key] = rep
                if rep.get("passed") is True:
                    pending.append(("remaining", cell))
                    print(
                        f"[{time.strftime('%H:%M:%S')}] PROMOTE {cell.key} -> queued remaining",
                        flush=True,
                    )
                else:
                    held_back.append(cell.key)
                    print(
                        f"[{time.strftime('%H:%M:%S')}] HOLD_BACK {cell.key}: pilot failed gate",
                        flush=True,
                    )
            else:
                rem_audits[cell.key] = rep
                _compile_cell_report(cell)

        if active and not finished_keys:
            per_model = [
                f"{m}:{len(running_sources_by_model[m])}({running_sources_by_model[m][0]})"
                for m in sorted(running_sources_by_model, key=_priority_rank)
            ]
            n_src = active_source_count()
            n_reg = len(active) - n_src
            pend_p = sum(1 for st, _ in pending if st == "pilot")
            pend_r = sum(1 for st, _ in pending if st == "remaining")
            print(
                f"[{time.strftime('%H:%M:%S')}] WAIT pipelined: actors={n_src}/{max_active_jobs} "
                f"regrades={n_reg} pend(P/R)={pend_p}/{pend_r} "
                f"done_rem={len(rem_audits)}/{len(cells)} held={len(held_back)} "
                f"failed={len(failures)} | " + ", ".join(per_model),
                flush=True,
            )
            time.sleep(poll_seconds)

    return {
        "pilot_audits": pilot_audits,
        "rem_audits": rem_audits,
        "held_back": held_back,
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="")
    parser.add_argument("--archives", default="mixed,no_corroborating")
    parser.add_argument("--variants", default="original,scoped")
    parser.add_argument("--thinking", default="on,off")
    parser.add_argument("--trials", type=int, default=2, choices=(1, 2, 3, 4, 5))
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--max-active-jobs", type=int, default=18)
    parser.add_argument("--max-regrade-rounds", type=int, default=2)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--python", default=DEFAULT_PY)
    args = parser.parse_args()

    lineup = parse_lineup(args.models)
    archives = tuple(a.strip() for a in args.archives.split(",") if a.strip())
    prompt_variants = tuple(v.strip() for v in args.variants.split(",") if v.strip())
    thinking_modes = tuple(t.strip() for t in args.thinking.split(",") if t.strip())
    cells, _ = build_cells(
        lineup=lineup,
        archives=archives,
        prompt_variants=prompt_variants,
        thinking_modes=thinking_modes,
        trials=args.trials,
    )

    _ensure_published(args.run_dir, python_bin=args.python)
    res = run_pipelined(
        cells,
        args.run_dir,
        max_active_jobs=args.max_active_jobs,
        max_regrade_rounds=args.max_regrade_rounds,
        poll_seconds=args.poll_seconds,
        python_bin=args.python,
    )

    # Compile final matrix reports and paired mixed vs no_corroborating contrasts.
    for pv in prompt_variants:
        for th in thinking_modes:
            try:
                _run_manage(
                    args.run_dir,
                    ["matrix-report", "--prompt-variant", pv, "--thinking", th],
                    python_bin=args.python,
                )
            except Exception:
                pass

    if "mixed" in archives and "no_corroborating" in archives:
        contrasts = []
        for spec in lineup:
            for th in thinking_modes:
                for pv in prompt_variants:
                    stem_m = _cell_stem(
                        spec.model,
                        "mixed",
                        prompt_variant=pv,
                        thinking=th,
                        context_tokens=spec.context_tokens,
                        trials=args.trials,
                    )
                    stem_nc = _cell_stem(
                        spec.model,
                        "no_corroborating",
                        prompt_variant=pv,
                        thinking=th,
                        context_tokens=spec.context_tokens,
                        trials=args.trials,
                    )
                    pa = args.run_dir / f"{stem_m}-tasks.json"
                    pb = args.run_dir / f"{stem_nc}-tasks.json"
                    if pa.is_file() and pb.is_file():
                        try:
                            cmp_res = _run_manage(
                                args.run_dir,
                                [
                                    "compare",
                                    "--export-a",
                                    str(pa),
                                    "--export-b",
                                    str(pb),
                                    "--label-a",
                                    "mixed",
                                    "--label-b",
                                    "no_corroborating",
                                    "--trials",
                                    str(args.trials),
                                ],
                                python_bin=args.python,
                            )
                            contrasts.append(
                                {
                                    "model": spec.display,
                                    "prompt_variant": pv,
                                    "thinking": th,
                                    **cmp_res,
                                }
                            )
                        except Exception as exc:
                            print(f"[compare] error on {spec.display}/{pv}/{th}: {exc}", flush=True)
        if contrasts:
            (args.run_dir / "paired-mixed-vs-no_corroborating.json").write_text(
                json.dumps(contrasts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
    print(
        f"[done] pipelined full-archive narrative campaign complete! "
        f"done_rem={len(res['rem_audits'])}/{len(cells)} held={len(res['held_back'])} "
        f"failed={len(res['failures'])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
