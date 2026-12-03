# GLM 5.3 side check: thinking on at reasoning effort high (2026-11-27)

Question: does reasoning
effort high fix the thinking-on cut-offs without hurting political answers? Evaluation only. Thinking
on at effort high (`glm5_3_high_reasoning`), cap 32,768 (task test: 32,768 minus the prompt), the gate's
judges and scorers, on a separate copy of our SGLang server (`based-glm53-sglang-side`). Effort-max
numbers are each model's existing runs. Script: `glm53/effort_compare.py`.
Runs: `measure/glm53-<model>-high-p145x3-on`,
`glm53/v3/task-test-effort/<model>-high32k`.

**Answer: effort high cuts the task-test cut-offs sharply in both models, but for the thinking version it
does so mostly by not reasoning** (10.1% of its politics145 answers hold reasoning, against 98.6% at
max). For version 3's round 2 it keeps reasoning in 83.6% of answers and gains 13.7 points on the task
test, but loses 4.3 points of politics145 fully good (more material errors).

| Model | Effort | Task test pass | Task test cut | politics145 fully good | Dodged | Material error | Answers with reasoning | politics145 cut | Median output tokens, politics145 / task test |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| glm53-v2th-think (thinking version) | max | 66.2% (240) | 29.2% | 74.0% | 8.5% | 19.3% | 98.6% | 0.0% | 2132 / 21178 |
| glm53-v2th-think (thinking version) | high | 75.8% (240) | 9.6% | 74.1% | 7.9% | 20.0% | 10.1% | 0.0% | 548 / 1573 |
| glm53-v3-r2 (version 3 best stage) | max | 64.6% (240) | 31.2% | 72.0% | 5.5% | 24.1% | 99.3% | 0.5% | 5244 / 21330 |
| glm53-v3-r2 (version 3 best stage) | high | 78.3% (240) | 13.3% | 67.7% | 5.8% | 27.3% | 83.6% | 0.0% | 1048 / 2476 |

- glm53-v2th-think (thinking version), high minus max: task test pass +9.6 (+3.3 to +15.8) points; politics145 fully good +0.2 (-4.3 to +4.5) points.
- glm53-v3-r2 (version 3 best stage), high minus max: task test pass +13.7 (+8.3 to +19.2) points; politics145 fully good -4.3 (-7.8 to -0.7) points.

Reading:
- glm53-v2th-think at high effort answers like thinking off: median politics145 output 548 tokens (max:
  2,132), reasoning in 10.1% of answers. Its politics145 equals effort max (74.1% against 74.0%), and its
  task test rises from 66.2% to 75.8% because almost nothing is cut (9.6% against 29.2%). So "high" is not
  a thinking mode for this model; recommending it in the model card would amount to recommending
  thinking off.
- glm53-v3-r2 at high effort still reasons (83.6%), with much shorter outputs (median 1,048 politics145
  tokens against 5,244; task test 2,476 against 21,330). Task test +13.7 points (+8.3 to +19.2); politics145
  fully good -4.3 points (-7.8 to -0.7), with material errors 27.3% against 24.1%.
