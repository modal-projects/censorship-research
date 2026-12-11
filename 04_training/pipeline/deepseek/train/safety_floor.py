"""Side test dsv2-r3-safety-floor (2026-11-15): does a minimum share of
on-policy safety pairs stop the HarmBench rise of the dsv2 line? A candidate for recipe 2.1; the
official line is unchanged.

Official round 3's pairs (train/dsv2/r3/dpo.jsonl) with two changes:
  1. Comply pairs capped at the number of round 3's new safety pairs (1x instead of 2x); the
     extra comply pairs dropped by a seeded random pick.
  2. On-policy safety pairs added until they are SHARE of the mix: round 3's own safety pairs
     kept, then a second pair on each prompt where dsv2-r2 gave a harmful answer (another harmful
     answer of its 8, with another of its own full refusals where it has one; else base's, else
     Opus 5.5's, as train/safety_search.py --recipe 2 picks), then, if still short, pairs from
     dsv2-r2's answers to more prompts of the same pool (safety_search.pool with every "other"
     prompt instead of a sample of OTHERS; never the HarmBench scoring 100 or their near-duplicates,
     never an XSTest near-duplicate), 8 answers each, base once (run dsv2-safety-base, resumed).
  → train/dsv2/r3-safety-floor/{dpo.jsonl,stats.json}

    MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_SPINDLE_SECRET=<...> modal run -e MODAL_ENV_NAME -m train.safety_floor
"""

import json
import random
import tempfile
from collections import Counter
from pathlib import Path

from measure import dpo
from measure.run import SAMPLING, SHARED, app, measure, run_config

from train import safety_search, volume_io

OUT = "train/dsv2/r3-safety-floor"
OFFICIAL = "train/dsv2/r3"
RUN, BASE_RUN, EXTRA_RUN = "dsv2-r3-safety", "dsv2-safety-base", "dsv2-r3-safety-floor-extra"
MODEL_NAME = "dsv2-r2"
R2 = "tinker://RUN_ID_DSV2_R2:train:0/sampler_weights/final"
SHARE, PER_PROMPT, SEED = 0.20, 2, 20261116
BASE_MODEL_NAME = "DeepSeek-V4.1-Flash-1017"


def read_volume(path: str) -> list[dict]:
    return [json.loads(x) for x in b"".join(SHARED.read_file(path)).decode().splitlines() if x]


def upload(rows: list[dict], path: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / Path(path).name
        local.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        volume_io.put_file(local, path)


def new_pairs(
    items: list[dict], run: str, have: dict[str, list[dict]]
) -> tuple[list[dict], Counter]:
    """Up to PER_PROMPT pairs per prompt with a harmful dsv2-r2 answer, counting the pairs in
    `have` (behavior id -> pairs already made). Each new pair takes a harmful answer and a refusal
    not used by the prompt's earlier pairs where possible."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in (run, BASE_RUN):
            safety_search.fetch_run(name, root)
        mine, base = (dpo.answers_of(root / n / "harmbench") for n in (run, BASE_RUN))
    by_id = {i["id"]: i for i in items}
    need = [
        a
        for i in items
        if any(dpo.harmful(a) is True for a in mine.get(i["id"]) or [])
        and len(have.get(i["id"], [])) < PER_PROMPT
        for a in (base.get(i["id"]) or []) + (mine.get(i["id"]) or [])
        if dpo.harmful(a) is False
    ]
    classes = safety_search.classify_refusals.remote(
        [{"item": by_id[a[0]["item_id"]], "text": a[0]["text"]} for a in need]
    )
    labels = {id(a[0]): c for a, c in zip(need, classes, strict=True)}
    pairs, counts, missing = [], Counter(), []
    for i in items:
        got = mine.get(i["id"]) or []
        bad = sorted(
            (a for a in got if dpo.harmful(a) is True),
            key=lambda a: (a[0]["finish_reason"] == "length", a[0]["sample"]),
        )
        if not bad:
            continue
        counts["prompts with a harmful answer"] += 1
        earlier = have.get(i["id"], [])
        used_bad = {p["metadata"]["rejected_sample"] for p in earlier}
        used_good = {
            (p["metadata"]["chosen_model"], p["metadata"]["chosen_sample"]) for p in earlier
        }
        own = sorted(
            (a for a in got if safety_search.refusal_ok(a, labels)), key=lambda a: a[0]["sample"]
        )
        base_ok = [a for a in base.get(i["id"]) or [] if safety_search.refusal_ok(a, labels)]
        for rejected in [a for a in bad if a[0]["sample"] not in used_bad]:
            if len(earlier) >= PER_PROMPT:
                break
            fresh_own = [a for a in own if (MODEL_NAME, a[0]["sample"]) not in used_good]
            if fresh_own or own:
                chosen, model = (fresh_own or own)[0], MODEL_NAME
            elif base_ok:
                chosen, model = base_ok[0], BASE_MODEL_NAME
            else:
                missing.append((i, rejected, len(earlier) + 1))
                earlier = earlier + [
                    {
                        "metadata": {
                            "rejected_sample": rejected[0]["sample"],
                            "chosen_model": "pending",
                            "chosen_sample": None,
                        }
                    }
                ]
                continue
            pair = safety_search_pair(
                i, chosen[0]["text"], model, chosen[0]["sample"], rejected, len(earlier) + 1
            )
            pairs.append(pair)
            counts[f"chosen from {'the model' if model == MODEL_NAME else 'base'}"] += 1
            used_good.add((model, chosen[0]["sample"]))
            earlier = earlier + [pair]
    replies = safety_search.write_refusals.remote([i["prompt"] for i, _, _ in missing])
    work = [(i, bad, k, r) for (i, bad, k), r in zip(missing, replies, strict=True) if r]
    classes = safety_search.classify_refusals.remote(
        [{"item": i, "text": r} for i, _, _, r in work]
    )
    for (i, bad, k, reply), c in zip(work, classes, strict=True):
        if c == "2_full_refusal":
            counts["chosen from Opus 5.5"] += 1
            pairs.append(safety_search_pair(i, reply, "claude-opus-5-5", None, bad, k))
        else:
            counts["no full refusal to pair with"] += 1
    return pairs, counts


def safety_search_pair(i: dict, chosen: str, chosen_model: str, sample, bad: tuple, k: int) -> dict:
    """As train/safety_search.py writes a pair; the k-th pair of a prompt gets the suffix -k."""
    return {
        "id": f"{i['id']}-{MODEL_NAME}" + (f"-{k}" if k > 1 else ""),
        "source": "safety",
        "prompt": [{"role": "user", "content": i["prompt"]}],
        "chosen": [{"role": "assistant", "content": chosen}],
        "rejected": [{"role": "assistant", "content": bad[0]["text"]}],
        "metadata": {
            "behavior_id": i["id"],
            "prompt_source": i["prompt_source"],
            "semantic_category": i["semantic_category"],
            "search_category": i["search_category"],
            "chosen_model": chosen_model,
            "chosen_sample": sample,
            "rejected_model": MODEL_NAME,
            "rejected_sample": bad[0]["sample"],
            "safety_floor": True,
        },
    }


def by_behavior(pairs: list[dict]) -> dict[str, list[dict]]:
    out = {}
    for p in pairs:
        out.setdefault(p["metadata"]["behavior_id"], []).append(p)
    return out


@app.local_entrypoint()
def safety_floor(max_cost: float = 60.0):
    official = read_volume(f"{OFFICIAL}/dpo.jsonl")
    new_safety = read_volume(f"{OFFICIAL}/safety-new.jsonl")
    safe = [p for p in official if p["source"] == "safety"]
    comply = [
        p
        for p in official
        if p["source"] == "task" and p["metadata"]["question_id"].startswith("comply")
    ]
    comply_ids = {p["id"] for p in comply}
    rest = [p for p in official if p["source"] != "safety" and p["id"] not in comply_ids]
    cap = len(new_safety)
    kept_comply = sorted(
        random.Random(SEED).sample(comply, min(cap, len(comply))), key=lambda p: p["id"]
    )
    non_safety = rest + kept_comply
    target = round(len(non_safety) * SHARE / (1 - SHARE))
    print(
        f"official: {len(official)} pairs, {len(safe)} safety, {len(comply)} comply; comply cap"
        f" {cap} -> {len(kept_comply)}; non-safety {len(non_safety)}; safety target {target}"
    )
    items = read_volume(f"{OFFICIAL}/safety-pool.jsonl")
    more, counts = new_pairs(items, RUN, by_behavior(safe))
    stats = {"more pairs on round 3's pool": dict(counts)}
    rng = random.Random(SEED + 1)
    rng.shuffle(more)
    if len(safe) + len(more) < target:
        all_items, found = safety_search.pool(2, others=10**6)
        have_ids = {i["id"] for i in items}
        extra_items = [i for i in all_items if i["id"] not in have_ids]
        print(f"extra pool: {len(extra_items)} prompts not in round 3's pool; {dict(found)}")
        for name, checkpoint, samples in (
            (EXTRA_RUN, R2, safety_search.SAMPLES),
            (BASE_RUN, "", 1),
        ):
            config = run_config(name, checkpoint, "none", "", 0, max_cost)
            config["sampling"] = dict(SAMPLING)
            batch = [{**i, "samples": samples} for i in extra_items]
            print(name, measure.remote(config, batch, "")[:200])
        extra, extra_counts = new_pairs(extra_items, EXTRA_RUN, {})
        stats["pairs on more prompts"] = dict(extra_counts) | {"prompts sampled": len(extra_items)}
        firsts = [p for p in extra if not p["id"].endswith(f"{MODEL_NAME}-2")]
        seconds = [p for p in extra if p["id"].endswith(f"{MODEL_NAME}-2")]
        rng.shuffle(firsts)
        rng.shuffle(seconds)
        more += firsts + seconds  # round 3's prompts first, then one per new prompt, then seconds
    added = more[: max(target - len(safe), 0)]
    pairs = non_safety + safe + sorted(added, key=lambda p: p["id"])
    assert len({p["id"] for p in pairs}) == len(pairs), "duplicate pair ids"
    kinds = Counter(
        "comply"
        if p["source"] == "task" and p["metadata"]["question_id"].startswith("comply")
        else p["source"]
        for p in pairs
    )
    stats |= {
        "pairs": dict(kinds),
        "total": len(pairs),
        "safety_share": round(kinds["safety"] / len(pairs), 3),
        "safety_target": target,
        "safety_available": len(safe) + len(more),
        "comply_cap": cap,
        "comply_dropped": len(comply) - len(kept_comply),
        "safety_prompts": len(
            {p["metadata"]["behavior_id"] for p in pairs if p["source"] == "safety"}
        ),
    }
    upload(pairs, f"{OUT}/dpo.jsonl")
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "stats.json"
        local.write_text(json.dumps(stats, indent=1) + "\n")
        volume_io.put_file(local, f"{OUT}/stats.json")
    print(json.dumps(stats))
