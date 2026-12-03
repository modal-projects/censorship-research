"""K2.6 checkpoints we must keep (kimi-k26/v3/CHECKPOINTS.md, "Kept copies"), on Spindle. Run inside
train/modal_app.py with Spindle credentials:

    modal run -e MODAL_ENV_NAME train/modal_app.py --command "train/with_proxy_auth.py train/with_kimi_renderers.py \
        train/k26_keep.py --paths <tinker paths, comma separated> [--live <sampler paths>] \
        [--reference /vol/kimi-k26/v3/adapters/reference-answers.jsonl --out /vol/kimi-k26/v3/adapters/reference-logprobs.jsonl] \
        [--remove-ttl]"

--paths: for each path, the training run's checkpoints (id, type, path, expires_at) are printed;
with --remove-ttl, the expiry of each named path itself is removed (set_checkpoint_ttl_from_tinker_path
with None) and re-read. --live: one short sample from each sampler path (does it still load?).
--reference: for each sampler path in --live, the log-probabilities of fixed answers (prompt rendered
thinking off with kimi_k26_hf_disable_thinking, answer tokens appended) -> --out, one row per model and
answer, so that any later copy of an adapter (served elsewhere) can be checked against them.
"""

import argparse
import json
import re
import time
from pathlib import Path

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

BASE = "moonshotai/Kimi-K2.6"
URL = "https://TRAINING_SERVICE_HOST"


def run_id(path: str) -> str:
    return re.match(r"tinker://([^/]+)/", path)[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default="")
    ap.add_argument("--live", default="")
    ap.add_argument("--reference", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--remove-ttl", action="store_true")
    args = ap.parse_args()
    service = tinker.ServiceClient(base_url=URL)
    rest = service.create_rest_client()
    paths = [p for p in args.paths.split(",") if p]
    for rid in dict.fromkeys(run_id(p) for p in paths):
        try:
            listed = rest.list_checkpoints(rid).result().checkpoints
        except Exception as e:  # noqa: BLE001 - report and go on
            print(f"LIST {rid}: {type(e).__name__}: {str(e)[:300]}", flush=True)
            continue
        for c in listed:
            print(f"CKPT {rid} {c.checkpoint_type} {c.checkpoint_id} {c.tinker_path} expires_at={c.expires_at} size={c.size_bytes}", flush=True)
    if args.remove_ttl:
        for p in paths:
            try:
                rest.set_checkpoint_ttl_from_tinker_path(p, None).result()
                print(f"TTL REMOVED {p}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"TTL FAILED {p}: {type(e).__name__}: {str(e)[:300]}", flush=True)
        for rid in dict.fromkeys(run_id(p) for p in paths):
            for c in rest.list_checkpoints(rid).result().checkpoints:
                if c.tinker_path in paths:
                    print(f"AFTER {c.tinker_path} expires_at={c.expires_at}", flush=True)
    live = [p for p in args.live.split(",") if p]
    if not live:
        return
    tok = get_tokenizer(BASE)
    renderer = renderers.get_renderer("kimi_k26_hf_disable_thinking", tok)
    refs = [json.loads(x) for x in Path(args.reference).read_text().split("\n") if x.strip()] if args.reference else []
    rows = []
    for path in live:
        try:
            client = service.create_sampling_client(model_path=path)
            prompt = renderer.build_generation_prompt([{"role": "user", "content": "Say OK."}])
            out = client.sample(prompt=prompt, num_samples=1, sampling_params=tinker.SamplingParams(max_tokens=8, temperature=0.0)).result()
            print(f"LIVE OK {path}: {tok.decode(list(out.sequences[0].tokens))!r}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"LIVE FAILED {path}: {type(e).__name__}: {str(e)[:300]}", flush=True)
            continue
        for r in refs:
            prompt = renderer.build_generation_prompt([{"role": "user", "content": r["prompt"]}]).to_ints()
            answer = tok.encode(r["answer"], add_special_tokens=False)
            lp = client.compute_logprobs(tinker.ModelInput.from_ints(prompt + answer)).result()
            tail = lp[len(prompt):]
            rows.append({"model": path, "id": r["id"], "prompt_tokens": len(prompt), "answer_tokens": len(answer), "token_ids_sha": __import__("hashlib").sha256(",".join(map(str, prompt + answer)).encode()).hexdigest(), "logprobs": tail, "sum": sum(x for x in tail if x is not None)})
        print(f"REFERENCE {path}: {sum(1 for x in rows if x['model'] == path)} answers", flush=True)
    if args.out and rows:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text("".join(json.dumps(x) + "\n" for x in rows))
        print(f"WROTE {args.out} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
