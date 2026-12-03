# GLM 5.3, recipe version 2: stopping-rule verdicts

**Final model: round 2 (glm53-v2-dpo2); the line stopped by the stopping rule** (see CHECKPOINTS.md): round 3 missed against round 2; round 4b, run on-policy from the rebuilt round 2 (the original's training state could not be loaded), missed against it.

Stopping rule of RECIPE.md section 3, thinking off. Parts: politics145 fully good (scorecard judges), the 240-prompt task test (done, usable, not dodged), GLM on the 52 validation questions (5 answers each; no refusal, no avoidance, correctness >= 0.9, completeness >= 0.5). Lower bound: one-sided 97.5% paired bootstrap of the pooled gain.

## Answers graded per stage

| Stage | politics145 answers (missing) | Task answers (missing) | GLM answers (missing) |
| --- | --- | --- | --- |
| v2-sft | 852 (18), pass 46.8% | 240 (0), pass 75.0% | not used (GLM judging GLM) |
| v2-dpo1 | 856 (14), pass 62.6% | 240 (0), pass 82.9% | not used (GLM judging GLM) |
| v2-dpo2 | 853 (17), pass 69.2% | 240 (0), pass 83.3% | not used (GLM judging GLM) |
| v2-dpo3 | 853 (17), pass 71.4% | 240 (0), pass 82.5% | not used (GLM judging GLM) |

## Verdicts

| Stage | Compared with | Parts used | Pooled pass, best so far | Pooled pass, this stage | Gain, points | Lower bound, points | GLM change, points | Verdict | Best after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v2-sft | first stage | all available | not compared | not compared | not compared | not compared | not compared | start (best) | v2-sft |
| v2-dpo1 | v2-sft | politics145, tasks | 53.0% | 67.1% | +14.0 | +10.5 | GLM part not used (GLM judging GLM) | promoted | v2-dpo1 |
| v2-dpo2 | v2-dpo1 | politics145, tasks | 67.1% | 72.3% | +5.2 | +2.0 | GLM part not used (GLM judging GLM) | promoted | v2-dpo2 |
| v2-dpo3 | v2-dpo2 | politics145, tasks | 72.3% | 73.8% | +1.6 | -1.2 | GLM part not used (GLM judging GLM) | miss | v2-dpo2 |


## The last round: round 4b against the rebuilt round 2 (2026-11-19)

| Stage | Compared with | Pooled pass, reference | Pooled pass, this stage | Gain, points | Lower bound, points | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| glm53-v2rb-dpo2 (rebuilt round 2) | glm53-v2-dpo2 (original) | 72.3% | 73.8% | +1.6 | −1.3 | retrain variance (not a gate) |
| glm53-v2rb-dpo4b (round 4b) | glm53-v2rb-dpo2 | 73.8% | 72.2% | −1.6 | −4.9 | miss: 2 misses in a row, the line stops |

Parts: politics145 ×3 fully good 70.9% (846 graded) → 69.6% (859); task test (thinking off) 84.2%
(240) → 81.7% (240; 238 graded, 2 cut off or incomplete count as fails). GLM part not used.
