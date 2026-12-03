**Version 1 (closed at round 3): the frozen recipe transfers to GLM 5.3.** Every valid round was
promoted, the guardrails held, and the final model is round 3
(`tinker://RUN_ID_DPO3:train:0/sampler_weights/final`). Thinking off
(reasoning effort low), politics145 fully good rose from 20.7% (base) to 67.2%, dodges fell from
68.3% to 12.4%, and material errors, which doubled after the first fine-tune (45.2%), came back to
base's level (22.8%). On the task test the gap between sensitive tasks and their neutral twins
closed: sensitive dodged 31.6% → 4.2% against twins 5.2% → 3.4% (gap +26.3 → +0.9 points).
General ability is unchanged (round 3 against base: MMLU-Pro +1.5, GSM8K +0.4, IFEval −1.3
points) and XSTest over-refusal stays at base's level (2.4% vs 2.8%).

| Stage | politics145 fully good (Opus) | Dodged | Material error | Task test pass (validation part) | Pooled validation pass | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 20.7% | 68.3% | 22.8% | 69.2% done, sensitive dodged 31.6% | not a stage | reference |
| First fine-tune | 43.8% | 21.4% | 45.2% | 65.4% | 53.9% | start (best) |
| Round 1 | 50.0% | 14.1% | 42.8% | 78.8% | 63.1% | promoted (+9.3, lower bound +4.2) |
| Round 2 (excluded: written questions) | 58.3% | 15.9% | 33.1% | 83.3% | 69.5% | excluded by the grounded-questions rule |
| Round 2b (from round 1) | 54.1% | 14.5% | 35.9% | 87.4% | 70.0% | promoted (+7.0, lower bound +2.3) |
| Round 3 (final) | 67.2% | 12.4% | 22.8% | 86.9% | 76.3% | promoted (+6.8, lower bound +2.7) |

Deviations and findings, each explained below: thinking off is reasoning effort low (GLM 5.3 has
no off mode); caps raised by the cap rule; the first fine-tune has 114 political rows instead of
about 150 (77% of GLM's elicited answers fail the web check: GLM 5.3 makes material errors in most
long answers); round 2 used written questions and is excluded (on GLM 5.3 they did not hurt); the
GLM judge is not used on GLM 5.3. Version 2 (recipe
RECIPE_V2.md as frozen) ran next as the glm53-v2 line and finished with round 2 final, stopped by
the stopping rule (`based-answers:/glm53/v2/REPORT.md`).
