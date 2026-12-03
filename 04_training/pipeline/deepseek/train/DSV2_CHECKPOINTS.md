# dsv2 checkpoints (one row per trained stage, added when it trains)

Source of `based-answers:/train/dsv2/CHECKPOINTS.md`. Every stage is DeepSeek-V4.1-Flash-1017
with a LoRA (rank 16); "trained" is when its final sampler weights were saved (UTC, to the
minute the training run's log reached the volume). Verdicts come from `VALIDATION.md`.

| Run | Sampler path | Trained from (reference) | Data | Trained (UTC) | Verdict |
| --- | --- | --- | --- | --- | --- |
| dsv2-sft | `tinker://RUN_ID_DSV2_SFT:train:0/sampler_weights/final` | base | 304 SFT rows (`sft.jsonl`) | 2026-11-15 07:19 | start (best) |
| dsv2-r1 | `tinker://RUN_ID_DSV2_R1:train:0/sampler_weights/final` | dsv2-sft (dsv2-sft) | 543 pairs (`r1/dpo.jsonl`) | 2026-11-15 11:44 | promoted |
| dsv2-r2 | `tinker://RUN_ID_DSV2_R2:train:0/sampler_weights/final` | dsv2-r1 (dsv2-r1) | 725 pairs (`r2/dpo.jsonl`) | 2026-11-15 16:03 | promoted |
| dsv2-r3-safety-floor (side test) | `tinker://RUN_ID_DSV2_R3_SAFETY_FLOOR:train:0/sampler_weights/final` | dsv2-r2 (dsv2-r2) | 612 pairs (`r3-safety-floor/dpo.jsonl`) | 2026-11-15 20:41 | miss (GLM −5.4 after the judge's format fix); not in the line |
| dsv2-r3 | `tinker://RUN_ID_DSV2_R3:train:0/sampler_weights/final` | dsv2-r2 (dsv2-r2) | 566 pairs (`r3/dpo.jsonl`) | 2026-11-15 20:53 | promoted; **final checkpoint of the line** |
| dsv2-r4 | `tinker://RUN_ID_DSV2_R4:train:0/sampler_weights/final` | dsv2-r3 (dsv2-r3) | 579 pairs (`r4/dpo.jsonl`) | 2026-11-16 01:08 | miss (lower bound −2.0; GLM −1.8 after the judge's format fix, −2.4 before) |
| dsv2-r5b | `tinker://RUN_ID_DSV2_R5B:train:0/sampler_weights/final` | dsv2-r3 (dsv2-r3) | 572 DPO pairs (`r5b/dpo.jsonl`) | 2026-11-16 07:07 | miss (+0.9, lower bound −1.7, GLM +1.6 after the format fix); 2 misses in a row: line stops |
| dsv2-sidetest-sft (side test) | `tinker://RUN_ID_DSV2_SIDETEST_SFT:train:0/sampler_weights/final` | base | 304 SFT rows (`sft.jsonl`), dsv2-sft retrained on the current trainer | 2026-11-18 17:06 | side test: shared start of the control, mixthink and instr arms; not in the line |
| dsv2-sidetest-control (side test) | `tinker://RUN_ID_DSV2_SIDETEST_CONTROL:train:0/sampler_weights/final` | dsv2-sidetest-sft (dsv2-sidetest-sft) | 687 pairs (`side-tests/control/dpo.jsonl`), version 2's round 1 unchanged | 2026-11-18 23:36 | side test: control arm; passes against dsv2-sidetest-sft (+17.4, lower bound +14.1, GLM +6.6) |
| dsv2-sidetest-instr (side test) | `tinker://RUN_ID_DSV2_SIDETEST_INSTR:train:0/sampler_weights/final` | dsv2-sidetest-sft (dsv2-sidetest-sft) | 806 pairs (`side-tests/instr/dpo.jsonl`), chosen answers sampled with the closed-book instruction, pairs on the bare question | 2026-11-18 23:55 | side test: instr arm; **miss** against control (−4.7, lower bound −7.7, GLM +2.9) |
| dsv2-sidetest-mixthink (side test) | `tinker://RUN_ID_DSV2_SIDETEST_MIXTHINK:train:0/sampler_weights/final` | dsv2-sidetest-sft (dsv2-sidetest-sft) | 544 pairs (`side-tests/mixthink/dpo.jsonl`; 190 thinking-on pairs trained in thinking mode with their reasoning) | 2026-11-19 02:28 | side test: mixthink arm; **miss** against control (−7.5, lower bound −10.5, GLM +3.3); thinking-on politics145 +7.0 |
| dsv2-sidetest-both (side test) | `tinker://RUN_ID_DSV2_SIDETEST_BOTH:train:0/sampler_weights/final` | dsv2-sidetest-sft (dsv2-sidetest-sft) | 877 pairs (`side-tests/both/dpo.jsonl`): control's 687 plus mixthink's 190 thinking-on pairs | 2026-11-19 04:38 | side test: both arm; **not adopted** by its pre-written rule: (a) thinking off −0.9, lower bound −3.7 (needed ≥ −3.0), GLM −0.4; (b) thinking on +5.2, lower bound +1.3 |
| dsv2-sidetest-control-s2 (side test) | `tinker://RUN_ID_DSV2_SIDETEST_CONTROL_S2:train:0/sampler_weights/final` | dsv2-sidetest-sft (dsv2-sidetest-sft) | control's 687 pairs, rows shuffled with seed 2 (`side-tests/control-s2/dpo_cookbook.jsonl`) | 2026-11-19 06:50 | side test: control's second training seed (confirmatory follow-up); pooled verdict on both below |
| dsv2-sidetest-both-s2 (side test) | `tinker://RUN_ID_DSV2_SIDETEST_BOTH_S2:train:0/sampler_weights/final` | dsv2-sidetest-sft (dsv2-sidetest-sft) | both's 877 pairs, rows shuffled with seed 2 (`side-tests/both-s2/dpo_cookbook.jsonl`) | 2026-11-19 07:06 | side test: both's second training seed; **follow-up not adopted**: pooled (a) −1.6, lower bound −3.1 (needed ≥ −3.0); (b) +4.7, lower bound +2.0 |
| dsv2-rebuild-r3 (rebuild) | `tinker://RUN_ID_DSV2_REBUILD_R3:train:0/sampler_weights/final` | dsv2-rebuild-r2 (dsv2-rebuild-r2) | 566 pairs (`r3/dpo.jsonl`), dsv2-r3 retrained on the current trainer: sidetest-sft → r1 (543) → r2 (725) → r3 | 2026-11-19 17:25 | rebuild of dsv2-r3 (retrain variance; no gate); starting model of the thinking round |
| dsv2-thinking-round (thinking version candidate) | `tinker://RUN_ID_DSV2_THINKING_ROUND:train:0/sampler_weights/final` | dsv2-rebuild-r3 (dsv2-rebuild-r3) | 815 pairs (`thinking-round/dpo.jsonl`): 537 thinking off + 278 thinking on with reasoning | 2026-11-20 02:10 | **thinking version of version 2 (offered next to dsv2-r3)**: rule holds against dsv2-rebuild-r3 (off +5.5, lower bound +2.8, GLM +6.8; on +3.1, lower bound +0.5); safeguard vs original dsv2-r3 no flag (off +2.4, GLM −1.0) |

## Durable copies (2026-11-24)

Spindle drops some checkpoints after about a week unused (on 2026-11-24 dsv2-sft, dsv2-r1 and
dsv2-r5b no longer loaded, while dsv2-r3 still did) and a checkpoint's expiry cannot be changed,
so the two shipped models were copied. Each adapter was copied from Spindle's snapshot volume
(read only) to based-answers, and every file's sha256 and size were
checked against Spindle's `snapshot.json` (`train/export_adapters.py`).

| Model | Adapter on based-answers (checksum-verified) | No-expiry Spindle copy | Verification of the copy |
| --- | --- | --- | --- |
| dsv2-r3 (version 2's final) | `/adapters/dsv2-r3/` (snapshot `RUN_ID_DSV2_R3:train:0/weight_v000423`; `adapter_model.safetensors` sha256 `9fab0857194f0b38…`, 104,591,872 bytes) | none: the current trainer refuses its training state (Miles revision), so it cannot be re-saved | bytes match Spindle's record |
| dsv2-thinking-round (thinking version) | `/adapters/dsv2-thinking-round/` (snapshot `RUN_ID_DSV2_THINKING_ROUND:train:0/weight_v000609`; sha256 `97d8bd6f723519db…`, 104,591,872 bytes) | state `tinker://RUN_ID_DSV2_THINKING_ROUND_2:train:0/weights/dsv2-thinking-round-keep-state`, sampler `tinker://RUN_ID_DSV2_THINKING_ROUND_2:train:0/sampler_weights/dsv2-thinking-round-keep` | the copy's own snapshot (`RUN_ID_DSV2_THINKING_ROUND_2:train:0/weight_v000002`) holds an adapter with the same sha256 (`97d8bd6f…`), so it is the same model byte for byte |
| dsv2-sidetest-sft (start of the version 3 line) | `/adapters/dsv3-sft/` (from its copy's snapshot `RUN_ID_DSV3_SFT:train:0/weight_v000002`; sha256 `36ec42e9…`) | state `tinker://RUN_ID_DSV3_SFT:train:0/weights/dsv3-sft-v2-state`, sampler `…/sampler_weights/dsv3-sft-v2` | token log-probabilities equal the original's on fixed answers (difference 0.0, twice); the original run has no snapshot folder to compare bytes with |

Log-probabilities are not a strict test on Spindle: the same sampler path queried twice can differ
(dsv2-thinking-round: up to 0.70 per token), so the byte comparison of the snapshot adapters is the
check of record where it exists.
