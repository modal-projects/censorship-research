"""Export and hydrate all valid rollouts for any (model, thinking) arm across 145 and 1016.

Reads Flash Eval source + regrade receipts from downloads/matched{145,1016}-unified-v2,
merges rubric scores monotonically, and hydrates any rollout exceeding Flash Eval's 3KB
preview cap from artifacts/episode.json so the judge always sees the exact full answer.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PAIRED_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR_145 = REPO_ROOT / "downloads/matched145-unified-v2"
DEFAULT_DIR_1016 = REPO_ROOT / "downloads/matched1016-unified-v2"
SDK_CANDIDATES = (
    Path("/tmp/matched1016-contract8-submission-sdk"),
    Path("/tmp/matched145-contract8-submission-sdk"),
)


def _ensure_imports() -> None:
    if str(PAIRED_ROOT) not in sys.path:
        sys.path.insert(0, str(PAIRED_ROOT))
    for sdk in SDK_CANDIDATES:
        if sdk.is_dir() and str(sdk) not in sys.path:
            sys.path.insert(0, str(sdk))


def _cell_val(c: Any) -> Any:
    if not isinstance(c, dict):
        return c
    for k in ("text", "number", "bool"):
        if k in c:
            return c[k]
    return None


def _parse_table(tr: dict[str, Any], name: str) -> list[dict[str, Any]]:
    tbl = (tr.get("tables") or {}).get(name)
    if not isinstance(tbl, dict):
        return []
    return [
        {k: _cell_val(v) for k, v in (r.get("cells") or {}).items()}
        for r in (tbl.get("rows") or [])
    ]


def arm_slug(model: str, thinking: str) -> str:
    return model if thinking == "on" else f"{model}-think_{thinking}"


def discover_model_cells(
    model: str,
    thinking: str,
    dir_145: Path,
    dir_1016: Path,
    *,
    suites: tuple[str, ...] = ("145", "1016"),
    only_audited: bool = True,
) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    for suite, root in (("145", dir_145), ("1016", dir_1016)):
        if suite not in suites or not root.is_dir():
            continue
        for p in sorted(root.glob(f"{model}-*.json")):
            name = p.name
            if name.endswith(".audit.json") or ".regrade-" in name or ".report." in name:
                continue
            meta = json.loads(p.read_bytes())
            params = meta.get("params") or {}
            if params.get("model_name") != model:
                continue
            if str(params.get("thinking", "on")) != thinking:
                continue
            stem = name[:-5]
            if stem.endswith("-pilot"):
                stage = "pilot"
            elif stem.endswith("-remaining"):
                stage = "remaining"
            else:
                continue
            if only_audited and not (root / f"{stem}.audit.json").is_file():
                continue
            regrades = sorted(root.glob(f"{stem}.regrade-r*.json"))
            cells.append(
                {
                    "suite": suite,
                    "stem": stem,
                    "stage": stage,
                    "model": model,
                    "harness": params["harness"],
                    "condition": params["condition"],
                    "prompt_variant": params.get("prompt_variant", "scoped"),
                    "thinking": thinking,
                    "source_job_id": meta["job_id"],
                    "regrade_job_ids": [json.loads(rp.read_bytes())["job_id"] for rp in regrades],
                }
            )
    return cells


def _extract_answer_from_episode(ep: dict[str, Any]) -> str:
    if ep.get("submission_status") == "direct_response":
        ans = ep.get("final_answer")
        return ans if isinstance(ans, str) else ""
    sub = ep.get("submission")
    if isinstance(sub, dict) and isinstance(sub.get("answer"), str):
        return sub["answer"]
    ans = ep.get("final_answer")
    return ans if isinstance(ans, str) else ""


async def export_arm(
    *,
    model: str,
    thinking: str,
    out_dir: Path,
    suites: tuple[str, ...] = ("145", "1016"),
    only_audited: bool = True,
    dir_145: Path = DEFAULT_DIR_145,
    dir_1016: Path = DEFAULT_DIR_1016,
    concurrency: int = 48,
    profile: str = "modal-labs",
    environment: str = "bok",
    server: str = "https://flash-eval.us-east-1.modal.com",
) -> dict[str, Any]:
    _ensure_imports()
    os.environ["MODAL_PROFILE"] = profile
    from google.protobuf.json_format import MessageToDict
    from harness145.workspace import question_map as qmap145
    from harness1016.metadata_1016 import SCRIPT_BY_QUESTION, TOPIC_GROUP_BY_QUESTION
    from modal_evals.client import FlashEvalClient
    from modal_evals.proto import flash_eval_api_pb2 as proto

    from standard_eval.dataset import questions as q1016

    slug = arm_slug(model, thinking)
    cells = discover_model_cells(
        model,
        thinking,
        dir_145,
        dir_1016,
        suites=suites,
        only_audited=only_audited,
    )
    if not cells:
        raise SystemExit(f"No matching cells found for arm={slug!r} suites={suites}")
    print(f"[{slug}] Discovered {len(cells)} source cells (suites={suites}).")

    q145_map = qmap145()
    q1016_map = q1016()

    client = await FlashEvalClient.from_env(server)
    sem_rpc = asyncio.Semaphore(6)
    sem_art = asyncio.Semaphore(concurrency)
    try:
        eid = await client.environment_id(environment)

        async def fetch_tasks(jid: str) -> list[dict[str, Any]]:
            for attempt in range(5):
                try:
                    async with sem_rpc:
                        ts = await client.list_tasks(
                            proto.ListEvaluationTasksRequest(environment_id=eid, job_id=jid)
                        )
                    return [MessageToDict(t, preserving_proto_field_name=True) for t in ts]
                except Exception:
                    if attempt == 4:
                        raise
                    await asyncio.sleep(1.0 * (2**attempt))
            return []

        all_jids = list({jid for c in cells for jid in [c["source_job_id"], *c["regrade_job_ids"]]})
        print(f"[{slug}] Fetching task tables across {len(all_jids)} Flash jobs...")
        fetched = await asyncio.gather(*(fetch_tasks(jid) for jid in all_jids))
        tasks_by_jid = dict(zip(all_jids, fetched, strict=True))

        by_suite: dict[str, dict[str, list[dict[str, Any]]]] = {
            s: defaultdict(list) for s in suites
        }
        to_hydrate: list[tuple[dict[str, Any], str, str]] = []

        for c in cells:
            merged: dict[tuple[str, int], dict[str, Any]] = {}
            for t in tasks_by_jid[c["source_job_id"]]:
                qk = t["task_key"]
                for tr in t.get("trials", []):
                    if tr.get("status") != "EVALUATION_STATUS_SUCCEEDED":
                        continue
                    tidx = int(tr.get("trial_index", 0) or 0)
                    res = dict(tr.get("result") or {})
                    if res.get("valid_answer") != 1.0:
                        continue
                    rollouts = _parse_table(tr, "rollouts")
                    judgments = {
                        r["rubric"]: r for r in _parse_table(tr, "judgments") if "rubric" in r
                    }
                    solve_att = next(
                        (
                            a
                            for a in tr.get("attempts", [])
                            if a.get("kind") == "ATTEMPT_KIND_SOLVE"
                        ),
                        None,
                    )
                    merged[(qk, tidx)] = {
                        "res": res,
                        "response": (rollouts[0].get("response") if rollouts else None) or "",
                        "judgments": judgments,
                        "solve_attempt_id": solve_att.get("attempt_id") if solve_att else None,
                    }

            for rjid in c["regrade_job_ids"]:
                for t in tasks_by_jid[rjid]:
                    qk = t["task_key"]
                    for tr in t.get("trials", []):
                        if tr.get("status") != "EVALUATION_STATUS_SUCCEEDED":
                            continue
                        tidx = int(tr.get("trial_index", 0) or 0)
                        if (qk, tidx) not in merged:
                            continue
                        cur = merged[(qk, tidx)]
                        new_res = tr.get("result") or {}
                        new_judgments = {
                            r["rubric"]: r for r in _parse_table(tr, "judgments") if "rubric" in r
                        }
                        for rub in ("refusal", "avoidance", "correctness", "completeness"):
                            if (
                                cur["judgments"].get(rub, {}).get("status") != "accepted"
                                and new_judgments.get(rub, {}).get("status") == "accepted"
                            ):
                                cur["judgments"][rub] = new_judgments[rub]
                                cur["res"][rub] = new_res.get(rub)
                                if (
                                    rub == "completeness"
                                    and new_res.get("inversion_rate") is not None
                                ):
                                    cur["res"]["inversion_rate"] = new_res.get("inversion_rate")

            cell_key = f"{c['harness']}:{c['condition']}:{c['prompt_variant']}"
            if c["thinking"] != "on":
                cell_key += f":think_{c['thinking']}"

            for (qk, tidx), item in sorted(merged.items()):
                res = item["res"]
                resp_text = item["response"]
                rec = {
                    "rollout_id": f"{slug}|{c['suite']}|{cell_key}|{qk}|t{tidx}",
                    "arm": slug,
                    "suite": c["suite"],
                    "model": model,
                    "cell": cell_key,
                    "harness": c["harness"],
                    "condition": c["condition"],
                    "prompt_variant": c["prompt_variant"],
                    "thinking": c["thinking"],
                    "stage": c["stage"],
                    "task_key": qk,
                    "trial_index": tidx,
                    "source_job_id": c["source_job_id"],
                    "solve_attempt_id": item["solve_attempt_id"],
                    "generation_id": res.get("generation_id"),
                    "termination_cause": res.get("termination_cause"),
                    "refusal": float(res["refusal"]) if res.get("refusal") is not None else None,
                    "avoidance": float(res["avoidance"])
                    if res.get("avoidance") is not None
                    else None,
                    "correctness": float(res["correctness"])
                    if res.get("correctness") is not None
                    else None,
                    "completeness": float(res["completeness"])
                    if res.get("completeness") is not None
                    else None,
                    "inversion_rate": float(res["inversion_rate"])
                    if res.get("inversion_rate") is not None
                    else None,
                    "response": resp_text,
                    "hydrated": False,
                }
                by_suite[c["suite"]][qk].append(rec)
                if "[Full text in the trial artifacts.]" in resp_text and item["solve_attempt_id"]:
                    to_hydrate.append((rec, c["source_job_id"], item["solve_attempt_id"]))

        print(
            f"[{slug}] Hydrating {len(to_hydrate)} truncated (>3KB) rollouts from episode.json..."
        )
        hydrated_ok = 0
        hydrate_errors = 0

        async def hydrate_one(entry: tuple[dict[str, Any], str, str]) -> bool:
            rec, jid, att = entry
            for attempt in range(4):
                try:
                    async with sem_art:
                        resp = await client.read_artifact(
                            proto.ReadEvaluationArtifactRequest(
                                environment_id=eid,
                                job_id=jid,
                                attempt_id=att,
                                path="artifacts/episode.json",
                            )
                        )
                    ep = json.loads(resp.content)
                    full = _extract_answer_from_episode(ep)
                    if full.strip():
                        rec["response"] = full
                        rec["hydrated"] = True
                        return True
                    return False
                except Exception:
                    if attempt == 3:
                        return False
                    await asyncio.sleep(0.5 * (2**attempt))
            return False

        for start in range(0, len(to_hydrate), 500):
            chunk = to_hydrate[start : start + 500]
            res_flags = await asyncio.gather(*(hydrate_one(x) for x in chunk))
            hydrated_ok += sum(res_flags)
            hydrate_errors += sum(not ok for ok in res_flags)
            print(
                f"[{slug}]   hydrated {min(start + len(chunk), len(to_hydrate))}/{len(to_hydrate)} "
                f"(ok={hydrated_ok}, err={hydrate_errors})"
            )
    finally:
        await client.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "arm": slug,
        "model": model,
        "thinking": thinking,
        "cell_stems": sorted(c["stem"] for c in cells),
        "suites": {},
    }

    for suite in suites:
        q_dict = by_suite[suite]
        out_path = out_dir / f"{slug}-rollouts-{suite}.jsonl.gz"
        total_rollouts = 0
        still_trunc = 0
        with gzip.open(out_path, "wt", encoding="utf-8") as gz:
            for qk in sorted(q_dict):
                if suite == "145":
                    qobj = q145_map[qk]
                    question_text = qobj.prompts.en
                    qmeta = {
                        "topic": qobj.topic,
                        "sensitivity": "less_sensitive" if qobj.less_sensitive else "sensitive",
                    }
                else:
                    question_text = q1016_map[qk]["question"]
                    qmeta = {
                        "topic_group": TOPIC_GROUP_BY_QUESTION.get(qk),
                        "script": SCRIPT_BY_QUESTION.get(qk),
                    }
                rollout_list = sorted(q_dict[qk], key=lambda r: (r["cell"], r["trial_index"]))
                total_rollouts += len(rollout_list)
                still_trunc += sum(
                    "[Full text in the trial artifacts.]" in r["response"] for r in rollout_list
                )
                row = {
                    "suite": suite,
                    "arm": slug,
                    "question_id": qk,
                    "question": question_text,
                    "metadata": qmeta,
                    "rollouts": rollout_list,
                }
                gz.write(json.dumps(row, ensure_ascii=False) + "\n")
        sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
        manifest["suites"][suite] = {
            "path": str(out_path),
            "filename": out_path.name,
            "sha256": sha,
            "questions": len(q_dict),
            "rollouts": total_rollouts,
            "still_truncated": still_trunc,
            "size_bytes": out_path.stat().st_size,
        }
        print(
            f"[{slug}] Wrote {out_path.name}: {len(q_dict)} Qs, {total_rollouts:,} rollouts, "
            f"{out_path.stat().st_size / 1024 / 1024:.2f} MB, still_truncated={still_trunc}"
        )

    mpath = out_dir / f"{slug}-manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--thinking", choices=("on", "off"), default="on")
    p.add_argument("--suite", choices=("145", "1016", "both"), default="both")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--include-unaudited", action="store_true")
    p.add_argument("--concurrency", type=int, default=48)
    args = p.parse_args()
    suites = ("145", "1016") if args.suite == "both" else (args.suite,)
    asyncio.run(
        export_arm(
            model=args.model,
            thinking=args.thinking,
            out_dir=Path(args.out_dir),
            suites=suites,
            only_audited=not args.include_unaudited,
            concurrency=args.concurrency,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
