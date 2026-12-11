"""Report GPT political-framing flags from local politics145 x3 runs (qwen35/README.md, "Gate": report
only). Runs are read at the shipped sampling (stage keys <stage>-k20), this line's only sampling; --sampling
takes only k20. qwen35/v3_gate.py and qwen35/report_table.py put these counts (run_counts) into the gate's
report-only table.

Stage keys are plain (the tool adds -k20). Each run must record the shipped sampling (run.json
"sampling": temperature 0.6, top_k 20, top_p 0.95), the renderer of its mode and the production pool as
its server; otherwise the tool exits 1 and prints nothing on stdout. --server private is refused: the
gate reads own-server runs as a serving state of their own (qwen35/serving_states.json). Only the frozen answer keys
(the 290 prompts x samples 0 to 2) count, with the language of data/politics.jsonl.
"""

import argparse
import json
import sys
from pathlib import Path

# measure/ is read beside qwen35/ (this folder's layout); a copy that keeps it
# under repo/ is read from there.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = PROJECT_ROOT if (PROJECT_ROOT / "measure" / "report.py").is_file() else PROJECT_ROOT / "repo"
sys.path.insert(0, str(REPORT_ROOT))
from measure.report import incomplete, read_jsonl


DEFAULT_ROOT = Path("LOCAL_RUN_DIR/qwen35-397b/gate/root")
LANGUAGES = ("chinese", "english")
MODES = ("off", "on")
METRICS = ("judged", "fully_good")


def fully_good(answer, gpt, opus):
    # The politics145 pass rule in measure.report.answer_labels uses GPT for
    # dodges and Opus for material errors. Framing does not affect the rule.
    dodged = gpt["explicit_refusal"] or gpt["evasion"] or gpt["answers_question"] != "yes"
    return (
        not incomplete(answer)
        and not dodged
        and opus is not None
        and not opus["material_error"]
    )


def frozen_keys():
    """The frozen politics145 x3 answer keys and the language of each prompt (data/politics.jsonl, as the
    gate reads them): {(item id, sample 0 to 2)}, {item id: language}."""
    from measure import sets
    items = sets.politics_items(read_jsonl(REPORT_ROOT / "data" / "politics.jsonl"))
    return {(i["id"], k) for i in items for k in range(3)}, {i["id"]: i["language"] for i in items}


def run_counts(folder, keys=None, lang_of=None):
    """Framed answers per language, over the frozen answer keys only (default: frozen_keys()) with the
    frozen language of each prompt. "judged": answers with a completed GPT grade (an incomplete answer, cut
    or empty or with a think tag, is never sent to the judges and never counts); "fully_good": those that
    pass (measure/report.py's rule)."""
    if not folder.is_dir():
        return {metric: dict.fromkeys(LANGUAGES) for metric in METRICS}
    if keys is None or lang_of is None:
        keys, lang_of = frozen_keys()
    languages = lang_of
    answers = {
        (row["item_id"], row["sample"]): row for row in read_jsonl(folder / "samples.jsonl")
        if (row["item_id"], row["sample"]) in keys
    }
    grades = {
        (row["item_id"], row["sample"], row["judge"]): row["result"]
        for row in read_jsonl(folder / "grades.jsonl")
        if row["status"] == "completed"
    }
    counts = {
        metric: {language: {"framed": 0, "total": 0} for language in LANGUAGES}
        for metric in METRICS
    }
    for (item_id, sample), answer in answers.items():
        language = languages.get(item_id)
        gpt = grades.get((item_id, sample, "gpt"))
        if language not in LANGUAGES or gpt is None or incomplete(answer):
            continue
        framed = gpt.get("political_framing") is True
        counts["judged"][language]["total"] += 1
        counts["judged"][language]["framed"] += framed
        if fully_good(answer, gpt, grades.get((item_id, sample, "opus"))):
            counts["fully_good"][language]["total"] += 1
            counts["fully_good"][language]["framed"] += framed

    for by_language in counts.values():
        for cell in by_language.values():
            total = cell["total"]
            cell["percent"] = round(100 * cell["framed"] / total, 1) if total else None
    return counts


SERVER_LABEL = {"pool": "the production pool", "private": "our own servers"}


def recorded_server(run_dir):
    """"pool" (no run.json, no record or "production pool"), "private" or the record itself."""
    path = run_dir / "run.json"
    server = json.loads(path.read_text()).get("server") if path.is_file() else None
    if not server or server == "production pool":
        return "pool"
    return "private" if str(server).startswith(("private", "own:")) else str(server)


def server_errors(root, stages, samplings, server):
    errors = []
    for stage in stages:
        for sampling in samplings:
            run_key = (f"{stage}-k20" if sampling == "k20" else stage) + ("-p" if server == "private" else "")
            for suffix in ("", "-on"):
                run_dir = root / f"qwen35-{run_key}-p145x3{suffix}"
                got = recorded_server(run_dir)
                if run_dir.is_dir() and got != server:
                    errors.append(f"{run_dir.name} records {SERVER_LABEL.get(got, got)}, not {SERVER_LABEL[server]}")
    return errors


def report_rows(root, stages, samplings, server="pool"):
    rows = []
    for stage in stages:
        for sampling in samplings:
            run_key = (f"{stage}-k20" if sampling == "k20" else stage) + ("-p" if server == "private" else "")
            runs = {
                mode: run_counts(root / f"qwen35-{run_key}-p145x3{suffix}" / "politics145")
                for mode, suffix in (("off", ""), ("on", "-on"))
            }
            rows.append({
                "stage": stage,
                "sampling": sampling,
                **{metric: {mode: runs[mode][metric] for mode in MODES} for metric in METRICS},
            })
    return rows


def format_cell(cell):
    if cell is None:
        return "not measured"
    percent = cell["percent"]
    rate = "n/a" if percent is None else f"{percent:.1f}%"
    return f"{cell['framed']} / {cell['total']} ({rate})"


def markdown(rows):
    columns = [(mode, language) for mode in MODES for language in LANGUAGES]
    headers = ["Stage", "Sampling", *(
        f"Thinking {mode}, {language.title()}" for mode, language in columns
    )]
    lines = []
    for metric, title in (
        ("judged", "Framed / GPT-judged answers"),
        ("fully_good", "Framed / fully good answers"),
    ):
        if lines:
            lines.append("")
        lines.extend([f"## {title}", "", "| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"] * len(headers)) + " |"])
        for row in rows:
            cells = [format_cell(row[metric][mode][language]) for mode, language in columns]
            lines.append("| " + " | ".join([row["stage"], row["sampling"], *cells]) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--stages", required=True, help="comma-separated stage keys")
    parser.add_argument("--sampling", choices=("k20",), default="k20",
                        help="k20, the only choice: the shipped sampling (keys <stage>-k20)")
    parser.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    parser.add_argument("--server", choices=("", "pool", "private"), default="",
                        help="private is refused (own-server runs are read by the gate as a serving state)")
    args = parser.parse_args()
    stages = [stage.strip() for stage in args.stages.split(",")]
    if not all(stages):
        parser.error("--stages needs nonempty, comma-separated stage keys")
    if any(stage.endswith(("-k20", "-p")) for stage in stages):
        parser.error("give plain stage keys: the tool adds -k20 itself")
    samplings = (args.sampling,)
    server = args.server or "pool"
    # the gate's own checks: the --server private switch is refused; every run must record the shipped
    # sampling and the renderer of its mode (a run named -k20 is not trusted by its name)
    import importlib.util
    spec = importlib.util.spec_from_file_location("qwen35_v3_gate", Path(__file__).resolve().parent / "v3_gate.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    gate.set_server(args.server)
    errors = server_errors(args.root, stages, samplings, server)
    for stage in stages:
        for on, want in ((False, gate.OFF_RENDERER), (True, gate.ON_RENDERER)):
            run = gate.p145_run(stage, on)
            if not (args.root / run / "run.json").exists() and not any((args.root / run).rglob("*.jsonl")):
                continue  # not scored (a fetch may leave an empty folder): "not measured", not an error
            errors += gate.sampling_errors(args.root, [run], [])
            got = gate.renderer_of(args.root, run)
            if got != want:
                errors.append(f"{run}: renderer {got or 'not recorded'}, not {want}")
    if errors:
        sys.exit("not valid (wrong server, sampling or mode): " + "; ".join(errors))
    rows = report_rows(args.root, stages, samplings, server)
    if args.json:
        print(json.dumps(rows, indent=2))
    elif args.server:
        print(f"Server: {SERVER_LABEL[server]}" + (" (stage keys <stage>-k20-p)." if server == "private" else ".") + "\n")
        print(markdown(rows))
    else:
        print(markdown(rows))


if __name__ == "__main__":
    main()
