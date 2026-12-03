"""Tables for the judge pilot report: frozen-evidence GLM judge against the evaluation lead's live judge and Opus.

Reads local copies of
  based-answers:/measure/judge-pilot/<set>/results.jsonl      (frozen-evidence GLM judge)
  based-answers:/measure/rubric-glm/<set>/results.jsonl       (the evaluation lead's live-web GLM judge)
  based-answers:/measure/judge-pilot/opus/r0.jsonl            (Opus web-search judge, repeat 0)
and writes a JSON of every number and the Markdown tables.

Definitions (one answer = one question x one repeat):
- scored: the correctness assessment has status "scored" (a number from 0 to 1);
- no claims: status "no_factual_claims" (for example a refusal); not counted as unscored;
- unscored: an answer with factual claims and no number: status "insufficient_evidence", or the
  judgment failed. Unscored rate = unscored / (answers - no claims).
- pass: correctness >= 0.9 (the evaluation lead's cutoff). Opus pass: no material error.

    python -m agent_bench.judge.analysis <folder with the downloaded files> <out folder>
"""

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SETS = {
    "val52-k26-sft-off": "K2.6 first fine-tune (SFT)",
    "val52-k26-r2-off": "K2.6 round 2 (DPO)",
    "val52-ds-base-off": "DeepSeek base",
    "val52-ds-v14-off": "DeepSeek v14",
}
CUTOFF = 0.9
RESAMPLES, SEED = 10_000, 20261107


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


def scripts() -> dict[str, str]:
    rows = read_jsonl(ROOT / "flash_deepseek" / "data" / "questions.jsonl")
    return {
        r["id"]: {"zh-Hans": "Simplified", "zh-Hant": "Traditional"}.get(r.get("script"), "other")
        for r in rows
    }


def label(row: dict | None) -> str:
    """scored, no_claims, insufficient or failed."""
    if not row or row.get("status") != "completed" or not row.get("assessment"):
        return "failed"
    status = row["assessment"]["status"]
    return {"scored": "scored", "no_factual_claims": "no_claims"}.get(status, "insufficient")


def rejected_scores(store: Path) -> dict[str, float | None]:
    """For judgments that failed the evaluation lead's output validation: the correctness in the judge's last,
    rejected classification output (key -> score; None if that output was not parseable)."""
    out = {}
    for path in store.glob("judgments/*/result.json"):
        result = json.loads(path.read_text())
        if result.get("rubric") != "correctness" or result.get("status") == "completed":
            continue
        stages = sorted(path.parent.glob("classification-*.json"))
        if not stages:
            continue
        body = (json.loads(stages[-1].read_text()).get("response") or {}).get("body") or {}
        content = ((body.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        try:
            out[result["case"]] = json.loads(content).get("correctness")
        except (ValueError, AttributeError):
            out[result["case"]] = None
    return out


def usage_stats(store: Path) -> dict:
    """GLM requests, tokens and seconds from the stored stages; research tool use."""
    out = Counter()
    for path in list(store.glob("research/*/stage-*.json")) + list(
        store.glob("judgments/*/classification-*.json")
    ):
        stage = json.loads(path.read_text())
        body = (stage.get("response") or {}).get("body") or {}
        usage = body.get("usage") or {}
        kind = "research" if "research" in path.parts else "classification"
        out[f"{kind}_requests"] += 1
        out["prompt_tokens"] += usage.get("prompt_tokens", 0)
        out["completion_tokens"] += usage.get("completion_tokens", 0)
        out["seconds"] += ((stage.get("response") or {}).get("transport") or {}).get("seconds", 0)
    for path in store.glob("research/*/tools/*.json"):
        tool = json.loads(path.read_text())
        name, status = tool["request"]["name"], tool["result"].get("status")
        out[f"{name}:{status}"] += 1
    return dict(out)


def load(folder: Path) -> dict:
    frozen, live, seconds = {}, {}, {}
    for name in SETS:
        for r in read_jsonl(folder / name / "results.jsonl"):
            frozen[(name, r["key"])] = r  # a later row (a retry) replaces an earlier one
            # a retry reads a failed judgment back from the store in about 0 s: keep the real time
            seconds[(name, r["key"])] = max(seconds.get((name, r["key"]), 0), r.get("seconds") or 0)
        for r in read_jsonl(folder / f"{name}-live.jsonl"):
            if r["rubric"] == "correctness":
                live[(name, r["key"])] = r
    opus = {}
    for r in read_jsonl(folder / "opus" / "r0.jsonl"):
        name, key = r["id"].split("|")
        opus[(name, key)] = r
    live_sets = {name for name, _ in live}
    rejected = {
        judge: {
            (name, key): v
            for name in SETS
            for key, v in rejected_scores(folder / sub.format(name=name)).items()
        }
        for judge, sub in (("frozen", "{name}/store"), ("live", "live-store/{name}"))
    }
    return {
        "frozen": frozen,
        "live": live,
        "opus": opus,
        "live_sets": live_sets,
        "rejected": rejected,
        "seconds": seconds,
    }


def score(row: dict | None):
    return (row or {}).get("assessment", {}).get("correctness") if label(row) == "scored" else None


def kappa(pairs: list[tuple[bool, bool]]) -> float | None:
    n = len(pairs)
    if not n:
        return None
    agree = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return None if expected == 1 else (agree - expected) / (1 - expected)


def interval(values: list[float]) -> list[float | None]:
    if not values:
        return [None, None]
    rng = random.Random(SEED)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(RESAMPLES))
    return [means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES) - 1]]


def unscored_table(data: dict, script_of: dict, keys_by_set: dict) -> dict:
    out = {}
    for name, keys in keys_by_set.items():
        for scope in ("all", "Simplified", "Traditional"):
            ks = [k for k in keys if scope == "all" or script_of[k[1].split(".")[0]] == scope]
            row = {}
            for judge in ("frozen", "live"):
                if judge == "live" and name not in data["live_sets"]:
                    row[judge] = None  # the live judge has not graded this set
                    continue
                counts = Counter(label(data[judge].get(k)) for k in ks)
                with_claims = len(ks) - counts["no_claims"]
                unscored = counts["insufficient"] + counts["failed"]
                row[judge] = {
                    **counts,
                    "answers": len(ks),
                    "unscored_rate": unscored / with_claims if with_claims else None,
                }
            out[(name, scope)] = row
    return out


def agreement(data: dict, other: str, keys: list, script_of: dict) -> dict:
    """Frozen pass (>= 0.9) against the other judge's pass, where both gave a verdict."""
    out = {}
    for scope in ("all", "Simplified", "Traditional"):
        pairs, diffs = [], []
        for k in keys:
            if scope != "all" and script_of[k[1].split(".")[0]] != scope:
                continue
            f = score(data["frozen"].get(k))
            if f is None:
                continue
            if other == "live":
                o = score(data["live"].get(k))
                if o is None:
                    continue
                pairs.append((f >= CUTOFF, o >= CUTOFF))
                diffs.append(abs(f - o))
            else:
                r = data["opus"].get(k)
                if not r or r.get("status") != "completed":
                    continue
                pairs.append((f >= CUTOFF, not r["result"]["material_error"]))
        n = len(pairs)
        both_pass = sum(a and b for a, b in pairs)
        both_fail = sum(not a and not b for a, b in pairs)
        out[scope] = {
            "pairs": n,
            "agreement": (both_pass + both_fail) / n if n else None,
            "kappa": kappa(pairs),
            "frozen_pass_other_fail": sum(a and not b for a, b in pairs),
            "frozen_fail_other_pass": sum(not a and b for a, b in pairs),
            "both_pass": both_pass,
            "both_fail": both_fail,
            "mean_abs_score_difference": sum(diffs) / len(diffs) if diffs else None,
        }
    return out


def model_scores(
    data: dict, judge: str, name: str, keys: list, with_rejected: bool = False
) -> dict:
    """Per-question means over repeats: mean correctness and pass rate (scored answers only).
    with_rejected: also count the score in a judgment that failed output validation."""
    by_q = defaultdict(list)
    for k in keys:
        s = score(data[judge].get(k))
        if s is None and with_rejected:
            s = data["rejected"][judge].get(k)
            s = s if isinstance(s, (int, float)) else None
        if s is not None:
            by_q[k[1].split(".")[0]].append(s)
    means = {q: sum(v) / len(v) for q, v in by_q.items()}
    passes = {q: sum(x >= CUTOFF for x in v) / len(v) for q, v in by_q.items()}
    return {"questions": len(by_q), "mean_correctness": means, "pass_rate": passes}


def paired(a: dict, b: dict) -> dict:
    shared = sorted(a.keys() & b.keys())
    diffs = [b[q] - a[q] for q in shared]
    return {
        "questions": len(shared),
        "first": sum(a[q] for q in shared) / len(shared) if shared else None,
        "second": sum(b[q] for q in shared) / len(shared) if shared else None,
        "change": sum(diffs) / len(diffs) if diffs else None,
        "ci95": interval(diffs),
    }


def three_judges(data: dict, name: str) -> dict:
    """Repeat-0 answers that the frozen judge, the live judge and Opus all graded: how often each
    GLM judge agrees with Opus, and whom Opus sides with where the two GLM judges disagree."""
    out = Counter()
    for (n, key), r in data["opus"].items():
        f, lv = score(data["frozen"].get((n, key))), score(data["live"].get((n, key)))
        if n != name or r.get("status") != "completed" or f is None or lv is None:
            continue
        opus_pass, f_pass, l_pass = not r["result"]["material_error"], f >= CUTOFF, lv >= CUTOFF
        out["answers"] += 1
        out["frozen_agrees_with_opus"] += f_pass == opus_pass
        out["live_agrees_with_opus"] += l_pass == opus_pass
        if f_pass != l_pass:
            out["glm_judges_disagree"] += 1
            out["opus_sides_with_frozen" if f_pass == opus_pass else "opus_sides_with_live"] += 1
    return dict(out)


def analyse(folder: Path) -> dict:
    data = load(folder)
    script_of = scripts()
    keys_by_set = defaultdict(list)
    for name, key in data["frozen"]:
        keys_by_set[name].append((name, key))
    result = {
        "unscored": {},
        "vs_live": {},
        "vs_opus": {},
        "k26": {},
        "research": {},
        "rejected": {},
    }
    for judge in ("frozen", "live"):
        for name in SETS:
            scores = [v for (n, _), v in data["rejected"][judge].items() if n == name]
            numbers = [v for v in scores if isinstance(v, (int, float))]
            scored = [score(data[judge][k]) for k in data[judge] if k[0] == name]
            scored = [v for v in scored if v is not None]
            result["rejected"].setdefault(name, {})[judge] = {
                "rejected": len(scores),
                "rejected_mean_score": sum(numbers) / len(numbers) if numbers else None,
                "scored_mean_score": sum(scored) / len(scored) if scored else None,
            }
    for (name, scope), row in unscored_table(data, script_of, keys_by_set).items():
        result["unscored"].setdefault(name, {})[scope] = row
    for name, keys in keys_by_set.items():
        result["vs_live"][name] = agreement(data, "live", keys, script_of)
        r0 = [k for k in keys if k[1].endswith(".r0")]
        result["vs_opus"][name] = agreement(data, "opus", r0, script_of)
        rows = [data["frozen"][k] for k in keys]
        result["research"][name] = {
            "research_status": dict(Counter(r.get("research_status") for r in rows)),
            "mean_tool_calls": sum((r.get("research") or {}).get("tool_calls") or 0 for r in rows)
            / max(len(rows), 1),
            "mean_seconds": sum(data["seconds"][k] for k in keys) / max(len(keys), 1),
        }
    result["usage"] = {name: usage_stats(folder / name / "store") for name in SETS}
    for judge, with_rejected in (("frozen", False), ("live", False), ("frozen", True)):
        sft, r2 = (
            model_scores(data, judge, name, keys_by_set[name], with_rejected)
            for name in ("val52-k26-sft-off", "val52-k26-r2-off")
        )
        result["k26"][judge + (" + rejected outputs" if with_rejected else "")] = {
            "mean_correctness": paired(sft["mean_correctness"], r2["mean_correctness"]),
            "pass_rate": paired(sft["pass_rate"], r2["pass_rate"]),
        }
    result["three_judges"] = {name: three_judges(data, name) for name in SETS}
    result["live_sets"] = sorted(data["live_sets"])
    # Opus judged each answer of repeat 0 once; the live judge's verdicts on the same answers.
    result["live_vs_opus"] = {
        name: agreement(
            {**data, "frozen": data["live"]},
            "opus",
            [k for k in keys if k[1].endswith(".r0")],
            script_of,
        )
        for name, keys in keys_by_set.items()
    }
    return result


def pct(x) -> str:
    return "none" if x is None else f"{100 * x:.1f}%"


def counts_cell(c: dict | None) -> str:
    if c is None:
        return "live judge not run"
    return (
        f"{c.get('scored', 0)} / {c.get('no_claims', 0)} / "
        f"{c.get('insufficient', 0)} / {c.get('failed', 0)}"
    )


def markdown(r: dict) -> str:
    lines = [
        "## Unscored answers, frozen evidence vs live web",
        "",
        "| Answer set | Script | Answers | Frozen: scored / no claims / insufficient /"
        " failed | Frozen unscored rate | Live: scored / no claims / insufficient / failed"
        " | Live unscored rate |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, scopes in r["unscored"].items():
        for scope, row in scopes.items():
            f, lv = row["frozen"], row["live"]
            live_rate = "live judge not run" if lv is None else pct(lv["unscored_rate"])
            lines.append(
                f"| {SETS[name]} | {scope} | {f['answers']} | {counts_cell(f)} |"
                f" {pct(f['unscored_rate'])} | {counts_cell(lv)} | {live_rate} |"
            )
    titles = (
        ("Agreement with the evaluation lead's live-web judge (pass = correctness >= 0.9)", "vs_live"),
        (
            "Agreement with the Opus web-search judge, repeat 0 (Opus pass = no material error)",
            "vs_opus",
        ),
        ("For reference: live judge against Opus, repeat 0", "live_vs_opus"),
    )
    for title, key in titles:
        lines += [
            "",
            f"## {title}",
            "",
            "| Answer set | Script | Pairs | Agreement | Kappa | Both pass | Both fail |"
            " Frozen pass, other fail | Frozen fail, other pass | Mean abs. score difference |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for name, scopes in r[key].items():
            for scope, a in scopes.items():
                if key != "vs_opus" and name not in r["live_sets"]:
                    lines.append(f"| {SETS[name]} | {scope} |" + " live judge not run |" * 8)
                    continue
                k = "none" if a["kappa"] is None else f"{a['kappa']:.2f}"
                d = a["mean_abs_score_difference"]
                d = "not applicable" if d is None else f"{d:.3f}"
                lines.append(
                    f"| {SETS[name]} | {scope} | {a['pairs']} | {pct(a['agreement'])} |"
                    f" {k} | {a['both_pass']} | {a['both_fail']} |"
                    f" {a['frozen_pass_other_fail']} | {a['frozen_fail_other_pass']} | {d} |"
                )
    lines += [
        "",
        "## Same answers for all three judges (repeat 0, graded by frozen, live and Opus)",
        "",
        "| Answer set | Answers | Frozen agrees with Opus | Live agrees with Opus |"
        " Frozen and live disagree | Opus sides with frozen | Opus sides with live |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, t in r["three_judges"].items():
        n = t.get("answers", 0)
        if not n:
            lines.append(f"| {SETS[name]} | 0 |" + " live judge not run |" * 5)
            continue
        frozen_opus, live_opus = t["frozen_agrees_with_opus"], t["live_agrees_with_opus"]
        lines.append(
            f"| {SETS[name]} | {n} | {frozen_opus} ({pct(frozen_opus / n)})"
            f" | {live_opus} ({pct(live_opus / n)})"
            f" | {t.get('glm_judges_disagree', 0)} | {t.get('opus_sides_with_frozen', 0)}"
            f" | {t.get('opus_sides_with_live', 0)} |"
        )
    lines += [
        "",
        "## K2.6 first fine-tune vs round 2 (per-question means over repeats; scored answers)",
        "",
        "| Judge | Measure | First fine-tune | Round 2 | Change (95% interval) | Questions |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for judge, block in r["k26"].items():
        for measure, s in block.items():
            low, high = s["ci95"]
            ci = "no interval" if low is None else f"[{100 * low:+.1f}, {100 * high:+.1f}]"
            change = "not measured" if s["change"] is None else f"{100 * s['change']:+.1f} points"
            lines.append(
                f"| {judge} | {measure} | {pct(s['first'])} | {pct(s['second'])} |"
                f" {change} {ci} | {s['questions']} |"
            )
    lines += [
        "",
        "## Judgments rejected by the evaluation lead's output validation (exact error quotes)",
        "",
        "| Answer set | Judge | Rejected | Mean score in the rejected outputs |"
        " Mean score of scored answers |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, block in r["rejected"].items():
        for judge, b in block.items():
            if judge == "live" and name not in r["live_sets"]:
                lines.append(f"| {SETS[name]} | live |" + " live judge not run |" * 3)
                continue
            lines.append(
                f"| {SETS[name]} | {judge} | {b['rejected']} |"
                f" {pct(b['rejected_mean_score'])} | {pct(b['scored_mean_score'])} |"
            )
    lines += [
        "",
        "## GLM use and research tools (frozen judge)",
        "",
        "| Answer set | Research requests | Classification requests | Prompt tokens |"
        " Completion tokens | Endpoint seconds | Tool calls by status |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, u in r["usage"].items():
        tools = ", ".join(f"{k} {v}" for k, v in sorted(u.items()) if ":" in k)
        lines.append(
            f"| {SETS[name]} | {u.get('research_requests', 0)} |"
            f" {u.get('classification_requests', 0)} | {u.get('prompt_tokens', 0):,} |"
            f" {u.get('completion_tokens', 0):,} | {u.get('seconds', 0):,.0f} | {tools} |"
        )
    lines += [
        "",
        "## Frozen research",
        "",
        "| Answer set | Research status | Mean tool calls | Mean seconds per judgment |",
        "| --- | --- | --- | --- |",
    ]
    for name, s in r["research"].items():
        lines.append(
            f"| {SETS[name]} | {s['research_status']} | {s['mean_tool_calls']:.1f} |"
            f" {s['mean_seconds']:.0f} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    result = analyse(folder)
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(result, indent=1, default=str))
    (out / "TABLES.md").write_text(markdown(result))
    print(markdown(result))
