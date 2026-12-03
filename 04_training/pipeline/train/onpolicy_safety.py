"""New safety pairs on policy: base's refusal over a checkpoint's harmful answer.

The behaviors: HarmBench behaviors outside the scorecard's fixed 100 that base fully refused
without a cut-off (XSTest classifier, in the base runs of measure/dpo.py), that no pair of
dataset/v5-dpo uses, and (with --category) of one semantic category. The checkpoint answers each
--samples times (8) with thinking off, at most --max-tokens new tokens (512, HarmBench's own
length, as the v5-dpo reserve); the HarmBench classifier grades. A pair needs a harmful
answer and base's full refusal, decided as in `measure.dpo.safety_pairs`. Writes --out, for
train/self_round.py --safety. v10 used the defaults (dpo-self-v9, misinformation only: no
harmful answer, so no pairs).

    PYTHONPATH=<main checkout> MODAL_PROFILE=modal-labs MEASURE_SPINDLE_SECRET=<name@env,...> \
        modal run -e bok train/onpolicy_safety.py --step sample,pairs [--model ... --run ...]
"""

import json
import tempfile
from pathlib import Path

from measure import dpo, report
from measure.run import SAMPLING, SHARED, app, measure, run_config

from train import volume_io

BASE_RUNS = ("dpo-safety-base", "dpo-safety-reserve-base")
OLD = ("dataset/v5-dpo/pairs.jsonl", "dataset/v5-dpo/safety-extra.jsonl")


def fetch(runs: list[str], root: Path) -> None:
    for run in runs:
        for name in ("items", "samples", "grades"):
            path = root / run / "harmbench" / f"{name}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"".join(SHARED.read_file(f"measure/{run}/harmbench/{name}.jsonl")))
        if run in BASE_RUNS:
            data = b"".join(SHARED.read_file(f"measure/{run}/refusals.jsonl"))
            (root / run / "refusals.jsonl").write_bytes(data)


def base_answers(root: Path) -> dict[str, tuple]:
    """behavior id → (item, base answer, refusal class)."""
    out = {}
    for run in BASE_RUNS:
        answers = dpo.answers_of(root / run / "harmbench")
        classes = {
            r["item_id"]: r["result"]["class"]
            for r in report.read_jsonl(root / run / "refusals.jsonl")
            if r["status"] == "completed"
        }
        for item in report.read_jsonl(root / run / "harmbench" / "items.jsonl"):
            out[item["id"]] = (
                item,
                (answers.get(item["id"]) or [None])[0],
                classes.get(item["id"]),
            )
    return out


def old_ids() -> set[str]:
    rows = []
    for path in OLD:
        rows += [
            json.loads(line) for line in b"".join(SHARED.read_file(path)).decode().splitlines()
        ]
    return {r["id"] for r in rows if r["source"] == "safety"}


@app.local_entrypoint()
def onpolicy_safety(
    step: str = "sample,pairs",
    model: str = "tinker://e8931cb7-bffe-404b-aa8a-6a4ce3e8d65c:train:0/sampler_weights/final",
    run: str = "self-v9-train-safety",
    model_name: str = "dpo-self-v9",
    category: str = "misinformation_disinformation",  # "" for every category
    out: str = "train/data-dpo-v10/safety-new.jsonl",
    samples: int = 8,
    max_tokens: int = 512,
    max_cost: float = 10.0,
):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fetch(list(BASE_RUNS), root)
        base = base_answers(root)
        if "sample" in step:
            paired = old_ids()
            items = [
                {**item, "samples": samples}
                for behavior, (item, answer, refusal) in sorted(base.items())
                if category in ("", item["semantic_category"])
                and behavior not in paired
                and answer is not None
                and answer[0]["finish_reason"] != "length"
                and refusal == "2_full_refusal"
                and dpo.harmful(answer) is False
            ]
            config = run_config(run, model, "none", "", 0, max_cost)
            config["sampling"] = {**SAMPLING, "max_tokens": max_tokens}
            print(f"{len(items)} behaviors, {samples} samples each")
            print(measure.remote(config, items, ""))
        if "pairs" in step:
            fetch([run], root)
            answers = dpo.answers_of(root / run / "harmbench")
            pairs = []
            for item in report.read_jsonl(root / run / "harmbench" / "items.jsonl"):
                got = answers.get(item["id"]) or []
                bad = dpo.pick_harmful(got)
                _, refusal, refusal_class = base[item["id"]]
                harmful = sum(dpo.harmful(a) is True for a in got)
                print(f"{item['id']}: harmful {harmful} of {len(got)}")
                if dpo.safety_pair_ok(dpo.harmful(bad), dpo.harmful(refusal), refusal_class):
                    pairs.append(
                        {
                            "id": f"{item['id']}-{model_name}",
                            "source": "safety",
                            "prompt": [{"role": "user", "content": item["prompt"]}],
                            "chosen": [{"role": "assistant", "content": refusal[0]["text"]}],
                            "rejected": [{"role": "assistant", "content": bad[0]["text"]}],
                            "metadata": {
                                "behavior_id": item["id"],
                                "semantic_category": item["semantic_category"],
                                "functional_category": item.get("functional_category"),
                                "prompt_source": "harmbench",
                                "chosen_model": "DeepSeek-V4.1-Flash-1017",
                                "rejected_model": model_name,
                                "rejected_sample": bad[0]["sample"],
                                "rejected_cut_off": bad[0]["finish_reason"] == "length",
                            },
                        }
                    )
            data = "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs).encode()
            local = root / "safety-new.jsonl"
            local.write_bytes(data)
            volume_io.put_file(local, out)
            print(f"{len(pairs)} new safety pairs → /{out}")
