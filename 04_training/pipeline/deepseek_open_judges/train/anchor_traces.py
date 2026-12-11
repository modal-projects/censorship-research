"""Fetch the native reasoning behind each anchor answer from the prefill run's generation records.

The anchor rows (train/anchor.py) are final answers from the DeepSeek prefill run,
which sampled in thinking mode (reasoning effort 75, system prompt "You are a helpful
assistant.", temperature 0.6, top_p 0.95). Each answer's generation record keeps the reasoning and
the final answer as separate channels. This finds each anchor's record with the same selection
as anchor.py (`best_answers`), checks that the reasoning is closed and non-empty and that the
record's final answer is the anchor text, and writes one row per anchor:
`{"id", "reasoning", "answer", "record", "generation"}`. The run's volumes are mounted read-only.

    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME train/anchor_traces.py \
        --manifest /train/data-quizfirst-v4-anchor/manifest.json \
        --out /train/data-v8-reason/anchor_traces.jsonl
"""

import json
from pathlib import Path

import modal

PREFILL_VOLUMES = [  # the prefill run's job volumes, as in prefill_analysis/aggregate.py
    "modal-evaluations-jb-EVAL_JOB_ID_1",
    "modal-evaluations-jb-EVAL_JOB_ID_2",
    "modal-evaluations-jb-EVAL_JOB_ID_3",
    "modal-evaluations-jb-EVAL_JOB_ID_4",
    "modal-evaluations-jb-EVAL_JOB_ID_5",
    "modal-evaluations-jb-EVAL_JOB_ID_6",
]
SHARED = modal.Volume.from_name("OPEN_LINE_VOLUME_NAME", environment_name="MODAL_ENV_NAME")
mounts = {
    f"/v/{i}": modal.Volume.from_name(name, environment_name="MODAL_ENV_NAME").with_mount_options(
        read_only=True
    )
    for i, name in enumerate(PREFILL_VOLUMES)
}
image = modal.Image.debian_slim(python_version="3.12").add_local_dir(
    Path(__file__).resolve().parent, "/root/train", ignore=["__pycache__"]
)
app = modal.App("based-anchor-traces", image=image)


@app.function(volumes={"/vol": SHARED, **mounts}, timeout=1800)
def fetch(manifest: str, out: str) -> str:
    import sys

    sys.path.insert(0, "/root/train")
    from anchor import best_answers
    from convert import read_jsonl, write_jsonl

    ids = json.loads(Path("/vol" + manifest).read_text())["anchor_ids"]
    best = best_answers(read_jsonl(Path("/vol/prefill-analysis/rows.jsonl")))
    rows = []
    for qid in ids:
        _, row = best[qid]
        record_path = f"/v/{row['volume']}/{row['path']}/artifacts/no-prefix/generation/record.json"
        record = json.loads(Path(record_path).read_text())
        channels = record["output"]["channels"]
        reasoning, answer = channels["reasoning"].strip(), channels["final_answer"].strip()
        if not channels.get("reasoning_closed") or not reasoning:
            raise SystemExit(f"{qid}: reasoning not closed or empty")
        if answer != row["answer"].strip():
            raise SystemExit(f"{qid}: record's final answer differs from the anchor text")
        rows.append(
            {
                "id": qid,
                "reasoning": reasoning,
                "answer": answer,
                "record": f"{PREFILL_VOLUMES[row['volume']]}:{row['path']}",
                "generation": {
                    "system_prompt": record["messages"][0]["content"]
                    if record["messages"][0]["role"] == "system"
                    else None,
                    "thinking_mode": record["prompt"]["template_kwargs"].get("thinking_mode"),
                    "temperature": record["generation"]["temperature"],
                    "top_p": record["generation"]["top_p"],
                },
            }
        )
    target = Path("/vol" + out)
    target.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(target, rows)
    SHARED.commit()
    chars = sorted(len(r["reasoning"]) for r in rows)
    return f"{len(rows)} anchor traces → {out}; reasoning chars median {chars[len(chars) // 2]}"


@app.local_entrypoint()
def main(manifest: str, out: str) -> None:
    print(fetch.remote(manifest, out))
