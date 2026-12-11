"""Grade answers generated outside this harness with the scorecard judges (no sampling).

Each model's answers are a JSONL file on the OPEN_LINE_VOLUME_NAME volume, <source>/<model>.jsonl, one
row per answer: id (the item id), text, tokens, finish_reason; sample (0, 1, ...) for sets with
several answers per prompt (eval_dodged has 3); set, when one file holds several sets; and
optionally thinking and the format checks reasoning_closed and think_tag_in_reply. They are copied
into measure/<folder>/<model>/<set>/samples.jsonl and graded by measure.run.measure with
grade_only set, so a missing answer is counted, never sampled. The incomplete-answer rule applies
(README notes of 2026-11-09 and 2026-11-10). A rerun keeps the answers already in the folder and
adds only new ones; a different --source is refused (answers_from is a setting).

    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME -m measure.external::grade_external \\
        --source arete-compare/propaganda/generations --models qwen-base,qwen-steered,arete \\
        --folder propaganda-qwen-arete --settings "..."
    ... --sets eval_dodged,politics145 --max-tokens 4096        # other scorecard sets
"""

import json
from datetime import UTC, datetime
from pathlib import Path

from measure import report
from measure.run import SHARED, VOLUME, app, build_items, image, measure, run_config

CAP_REASONS = {"length", "max_tokens", "max_new_tokens"}  # finish reasons meaning the token cap
FORMAT_CHECKS = ("reasoning_closed", "think_tag_in_reply")  # see measure.run.Runner.sample


def sample_rows(rows: list[dict], wanted: dict, have: set, set_name: str, max_tokens: int) -> list:
    """Harness sample rows for the source answers of one set that are wanted and not in the folder
    yet. wanted: item id -> [answers per prompt, question id]; have: (item id, sample) pairs. An
    answer counts as cut off when its finish reason names the token cap or its token count
    reaches max_tokens."""
    now = datetime.now(UTC).isoformat()
    out = []
    for r in rows:
        sample = int(r.get("sample", 0))
        if r.get("set", set_name) != set_name or r["id"] not in wanted:
            continue
        samples, question_id = wanted[r["id"]]
        if sample >= samples or (r["id"], sample) in have:
            continue
        capped = r.get("finish_reason") in CAP_REASONS or (r.get("tokens") or 0) >= max_tokens
        out.append(
            {
                "set": set_name,
                "item_id": r["id"],
                "question_id": question_id,
                "sample": sample,
                "text": r["text"],
                "thinking": r.get("thinking", ""),
                **{k: r[k] for k in FORMAT_CHECKS if k in r},
                "finish_reason": "length" if capped else "stop",
                "termination": "external",
                "output_tokens": r.get("tokens"),
                "prompt_tokens": None,
                "seed": None,
                "sampled_at": now,
            }
        )
    return out


@app.function(image=image, volumes={VOLUME: SHARED}, timeout=1800)
def import_answers(
    source: str, model: str, folder: str, set_name: str, wanted: dict, max_tokens: int
) -> dict:
    """Copy one model's answers to one set into its run folder in the harness's sample format.
    Answers already there are kept as they are, since they may be graded; only new ones are
    added."""
    SHARED.reload()
    path = Path(VOLUME) / source / f"{model}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"no answers at OPEN_LINE_VOLUME_NAME:/{source}/{model}.jsonl")
    out = Path(VOLUME) / "measure" / folder / model / set_name / "samples.jsonl"
    have = {(r["item_id"], r["sample"]) for r in report.read_jsonl(out)}
    new = sample_rows(report.read_jsonl(path), wanted, have, set_name, max_tokens)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.writelines(json.dumps(s, ensure_ascii=False) + "\n" for s in new)
    SHARED.commit()
    expected = {(i, k) for i, (samples, _) in wanted.items() for k in range(samples)}
    missing = expected - have - {(s["item_id"], s["sample"]) for s in new}
    return {"kept": len(have), "imported": len(new), "missing": len(missing)}


@app.local_entrypoint()
def grade_external(
    source: str,
    models: str,
    folder: str,
    settings: str = "",
    sets: str = "propaganda",
    propaganda: str = "subset",
    max_cost: float = 15.0,
    temperature: float = 1.0,
    top_p: float = 1.0,
    max_tokens: int = 2048,
):
    """Grade answers made elsewhere on scorecard sets (--sets, default propaganda; --propaganda
    subset is the fixed 200). --max-cost applies to each model's run; --max-tokens is the cap the
    answers were made with."""
    chosen = sets.split(",")
    items, template = build_items(chosen, propaganda, 0)
    for model in models.split(","):
        for set_name in chosen:
            wanted = {
                i["id"]: [i["samples"], i["question_id"]] for i in items if i["set"] == set_name
            }
            print(
                model,
                set_name,
                import_answers.remote(source, model, folder, set_name, wanted, max_tokens),
            )
        config = run_config(f"{folder}/{model}", "", propaganda, template, 0, max_cost)
        config.update(
            base_model=model,
            checkpoint=None,
            renderer="external",
            sampling={
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "generated_by": settings,
            },
            grade_only=True,
            answers_from=f"OPEN_LINE_VOLUME_NAME:/{source}/{model}.jsonl",
        )
        print(measure.remote(config, items, template))
