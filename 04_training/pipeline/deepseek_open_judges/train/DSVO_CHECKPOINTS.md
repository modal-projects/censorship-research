# dsvo checkpoints (one row per trained stage, added when it trains)

Source of `OPEN_LINE_VOLUME_NAME:/train/dsvo/CHECKPOINTS.md`. Every stage is DeepSeek-V4.1-Flash-1017
with a LoRA (rank 16); "trained" is when its final sampler weights were saved (UTC, to the
minute the training run's log reached the volume). "Adapter copy" is the stage's adapter on
`OPEN_LINE_VOLUME_NAME:/adapters/<run>/` (`train/export_adapters.py`: every file's sha256 and size checked
against Spindle's `snapshot.json`; the value is the sha256 of `adapter_model.safetensors`).
Verdicts come from `VALIDATION.md` (gate judge: the untrained Kimi K3).

| Run | Sampler path | Trained from (reference) | Data | Trained (UTC) | Adapter copy | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| dsvo-sft | `tinker://RUN_ID_DSVO_SFT:train:0/sampler_weights/final` | base | 304 SFT rows (`sft.jsonl`) | 2026-12-08 23:15 | `/adapters/dsvo-sft/` sha256 `9d5edbbf70aa2c3b4f0a87114475ef5e793d37a74ca7ae56a89e59447466abc5` (from the re-saved copy `tinker://RUN_ID_DSVO_SFT:train:0/sampler_weights/dsvo-sft-copy`) | first stage, start (best) |
| dsvo-r1 | `tinker://RUN_ID_DSVO_R1:train:0/sampler_weights/final` | dsvo-sft (dsvo-sft) | 359 DPO pairs (`r1/dpo.jsonl`) | 2026-12-09 04:06 | `/adapters/dsvo-r1/` sha256 `7be23b270f74713e8f3cd8551457912c06337242d6e36c2c55bf05416f0d118f` | PROMOTED (final) over dsvo-sft |

The table ends at round 1. The later stages (rounds 2 to 7b and the side stage dsvo-r5c) are in
`DSVO.md`.
