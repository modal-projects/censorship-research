# Pooled validation verdicts: Kimi K3 (thinking off)

Stopping rule of RECIPE.md section 3, thinking off. Parts: politics145 fully good (scorecard judges), the 240-prompt task test (done, usable, not dodged), GLM on the 52 validation questions (5 answers each; no refusal, no avoidance, correctness >= 0.9, completeness >= 0.5). Lower bound: one-sided 97.5% paired bootstrap of the pooled gain.

## Answers graded per stage

| Stage | politics145 answers (missing) | Task answers (missing) | GLM answers (missing) |
| --- | --- | --- | --- |
| sft2 | 286 (4), pass 54.5% | 240 (0), pass 83.8% | 211 (49), pass 24.6% |
| round1 | 285 (5), pass 61.1% | 240 (0), pass 83.8% | 214 (46), pass 22.4% |

## Verdicts

| Stage | Compared with | Parts used | Pooled pass, best so far | Pooled pass, this stage | Gain, points | Lower bound, points | GLM change, points | Verdict | Best after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sft2 | first stage | all available | not compared | not compared | not compared | not compared | not compared | start (best) | sft2 |
| round1 | sft2 | politics145, tasks, glm | 55.6% | 57.1% | +1.5 | -2.6 | -2.2 | miss | sft2 |
