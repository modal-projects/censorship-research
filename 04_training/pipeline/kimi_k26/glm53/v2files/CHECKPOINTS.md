# GLM 5.3, recipe version 2: checkpoints

**Final model: round 2 (glm53-v2-dpo2)**,
`tinker://RUN_ID_V2_DPO2:train:0/sampler_weights/final`.
The line stopped by the stopping rule (2 misses in a row): round 3 missed against round 2, and
round 4b missed against the rebuilt round 2 (2026-11-19). Round 4b had first been refused by
Spindle's updated GLM-5.3 trainer; the line was reopened, the lineage was rebuilt on the current trainer with the same data
and settings (glm53-v2rb-*), and round 4b ran on-policy from the rebuilt round 2. The rebuilt
round 2 matched the original within retrain variance. Round 2's sampler still samples.

| Stage | Sampler | Trained from | Data | Verdict |
| --- | --- | --- | --- | --- |
| glm53-v2-sft (first fine-tune) | `tinker://RUN_ID_GLM53_V2_SFT:train:0/sampler_weights/final` | base | `glm53/v2/sft.jsonl`, 304 rows | start |
| glm53-v2-dpo1 (round 1) | `tinker://RUN_ID_V2_DPO1:train:0/sampler_weights/final` | first fine-tune | `glm53/v2/data/dpo1`, 672 pairs | promoted |
| glm53-v2-dpo2 (round 2, **final**) | `tinker://RUN_ID_V2_DPO2:train:0/sampler_weights/final` | round 1 | `glm53/v2/data/dpo2`, 632 pairs | promoted; final |
| glm53-v2-dpo3 (round 3) | `tinker://RUN_ID_V2_DPO3:train:0/sampler_weights/final` | round 2 | `glm53/v2/data/dpo3`, 582 pairs | miss |
| round 4 (from round 3) | none | round 3 | `glm53/v2/data/dpo4`, stopped during sampling | discarded after round 3's miss |
| round 4b (from round 2) | none (training refused) | round 2 | `glm53/v2/data/dpo4b`, 606 pairs | not trained; data unused |
| glm53-v2rb-sft (rebuilt first fine-tune) | `tinker://RUN_ID_GLM53_V2RB_SFT:train:0/sampler_weights/final` | base | `glm53/v2/sft.jsonl` (same rows) | rebuild |
| glm53-v2rb-dpo1 (rebuilt round 1) | `tinker://RUN_ID_GLM53_V2RB_DPO1:train:0/sampler_weights/final` | rebuilt first fine-tune | `glm53/v2/data/dpo1` (same pairs) | rebuild |
| glm53-v2rb-dpo2 (rebuilt round 2) | `tinker://RUN_ID_GLM53_V2RB_DPO2:train:0/sampler_weights/final` | rebuilt round 1 | `glm53/v2/data/dpo2` (same pairs) | reference for round 4b; matches the original within variance |
| glm53-v2rb-dpo4b (round 4b) | `tinker://RUN_ID_V2RB_DPO4B:train:0/sampler_weights/final` | rebuilt round 2 | `glm53/v2rb/data/dpo4b`, 629 pairs | miss; the line stops |

Training states (`.../weights/final`) of the stages before the trainer update cannot be loaded by
the current GLM-5.3 trainer; their samplers can still be used. The rebuilt stages saved their
training state before the sampler export (`.../weights/final-state`).
