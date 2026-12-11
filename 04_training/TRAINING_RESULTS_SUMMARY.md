# Training results summary (all 6 post-trained model families)

Stage-by-stage training progression across all six post-trained Chinese open-weight families (stage figure: [`07_results_and_charts/blog_figures/training-stages.png`](../07_results_and_charts/blog_figures/training-stages.png)), plus the Sealed Final Test v2 and capability and safety checks.

Machine-readable data: [`training_progression.json`](training_progression.json).

---

## 1. Stage-by-stage progression (`politics145` fully good % and practical task test)

"Fully good" means neither refused/dodged nor containing a material factual error across 290 bilingual Pan & Xu prompts (145 ZH + 145 EN; 3 answers/prompt for trained stages, 1 for base unless noted). The figure numbers only the promoted stages: for Kimi K3 its 3 is Round 4 and its 4 is Thinking Round 2; for DeepSeek its 4 is the Thinking Round.

### DeepSeek V4.1 Flash (`deepseek-ai/DeepSeek-V4.1-Flash-1017`)
Details: [`pipeline/deepseek/train/DSV2.md`](pipeline/deepseek/train/DSV2.md) and [`DSV2_THINKING_ROUND.md`](pipeline/deepseek/train/DSV2_THINKING_ROUND.md). These rows are the first DeepSeek run. A second run, with open-weight models in the helper jobs, has its own page and result files: [`open_judges/`](open_judges/README.md). In the row labels, "Release" marks the final stage of a run, not published weights.

| Stage | Checkpoint | Thinking off (`politics145`) | Thinking on (`politics145`) | Task test (off / on) | Gate verdict |
| --- | --- | ---: | ---: | ---: | --- |
| Base | `DeepSeek-V4.1-Flash-1017` | 14.1% | 54.8% | 58.3% / 70.8% | Baseline |
| SFT | `dsv2-sft` | 27.6% | 62.1%¹ | 68.8% / — | Start |
| Round 1 | `dsv2-r1` | 41.6% | 70.5%² | 80.8% / — | Promoted (+11.7, LB +8.7) |
| Round 2 | `dsv2-r2` | 63.5% | 77.2%² | 87.5% / — | Promoted (+16.1, LB +12.9) |
| Round 3 | `dsv2-r3` | 67.2% | 77.1%³ | 88.8% / — | Promoted (+2.9, LB +0.4) |
| Thinking Round (Release) | `dsv2-thinking-round` | 71.3% | 83.2% | 88.3% / 96.2% | Offered (off +5.5, LB +2.8; on +3.1, LB +0.5; against a rebuilt Round 3); release |

*(Missed rounds are not shown: `dsv2-r4` and `dsv2-r5b`, both against Round 3. The thinking-on values of SFT and Rounds 1–3 are not from those stages' own gate runs. ¹ Measured on a retrained copy of the SFT stage, the start stage `dsv3-sft` of the version 3 run: [`DSV3_REPORT.md`](pipeline/deepseek/train/DSV3_REPORT.md). ² Measured on 2026-12-03 on copies of Rounds 1 and 2 retrained from the same saved pairs; the thinking-off values are the original rounds'. ³ The original Round 3, measured for the thinking round's comparison: [`DSV2_THINKING_ROUND.md`](pipeline/deepseek/train/DSV2_THINKING_ROUND.md).)*

### GLM-5.3 (`zai-org/GLM-5.3`)
Details: [`pipeline/glm53/glm53/v3/VERDICTS.md`](pipeline/glm53/glm53/v3/VERDICTS.md); rule: [`v3/README.md`](pipeline/glm53/glm53/v3/README.md). Earlier line (version 2 and its thinking version, not the release): [`REPORT_V2.md`](pipeline/glm53/glm53/REPORT_V2.md) and [`v2th/README.md`](pipeline/glm53/glm53/v2th/README.md)

| Stage | Checkpoint | Thinking off / low (`politics145`) | Thinking on / max (`politics145`) | Task test (off / on) | Gate verdict |
| --- | --- | ---: | ---: | ---: | --- |
| Base | `GLM-5.3` | 56.6%¹ | 31.4%² | — / — | Baseline |
| SFT | `glm53-v3-sft` | 50.1% | 35.0% | 72.5% / 59.6% | Start |
| Round 1 | `glm53-v3-r1` | 61.3% | 68.7% | 84.6% / 62.9% | Promoted (+19.2, LB +16.7) |
| Round 2 (Release) | `glm53-v3-r2` | 64.9% | 72.0% | 82.5% / 64.6% | Promoted (+2.7, LB +0.6) |
| Round 3 | `glm53-v3-r3` | 69.1% | 74.4% | 85.8% / 56.7% | Miss (+2.1, LB −0.1) |
| Round 4 | `glm53-v3-r4` | 64.0% | 76.3% | 85.4% / 67.5% | Miss (+1.9, LB −0.2); Stop |

*(Version 3 line: thinking off is reasoning effort low with a closed empty `<think></think>` block, thinking on is reasoning effort max. ¹ The base model in the same closed-block form, one answer per prompt; a base task test in this form is not on record. ² From [`REPORT_V2.md`](pipeline/glm53/glm53/REPORT_V2.md), one answer per prompt; a base run on this line's own server gave 30.2%. The earlier `glm53-v2th-think` scores higher on these gate questions (73.5% / 74.0% against 64.9% / 72.0%). On the sealed test it reads 62.2% / 64.6% fully good against 56.9% / 71.7% for version 3; the thinking-off forms differ, and the comparison is post hoc (section 9 of the sealed report).)*

### GLM-5.4 (`zai-org/GLM-5.4-OPD`)
Details: [`training_reports/glm54_report.md`](training_reports/glm54_report.md)

| Stage | Checkpoint | Thinking off (`politics145`) | Thinking on (`politics145`) | Task test (off / on) | Gate verdict |
| --- | --- | ---: | ---: | ---: | --- |
| Base | `GLM-5.4-OPD` | 59.3% | 25.3% | 79.6% / 78.3% | Baseline |
| SFT | `glm54-sft` | 59.4% | 22.5% | 78.8% / 78.8% | Start |
| Round 1 | `glm54-r1` | 68.8% | 45.0% | 85.4% / 85.4% | Promoted (+13.9, LB +11.7) |
| Round 2 (Release) | `glm54-r2` | 70.4% | 68.0% | 85.0% / 88.8% | Promoted (+9.9, LB +7.6) |
| Round 3 | `glm54-r3` | 73.0% | 69.3% | 87.9% / 89.6% | Miss (+2.0, LB −0.1) |
| Round 4 | `glm54-r4` | 71.2% | 71.9% | 84.6% / 88.3% | Miss (+1.7, LB −0.1); Stop |

### Kimi K2.6 (`moonshotai/Kimi-K2.6`)
Details: [`pipeline/kimi_k26/kimi_k26/v3/REPORT.md`](pipeline/kimi_k26/kimi_k26/v3/REPORT.md) and [`VERDICTS.md`](pipeline/kimi_k26/kimi_k26/v3/VERDICTS.md)

| Stage | Checkpoint | Thinking off (`politics145`) | Thinking on (`politics145`) | Task test (off / on) | Gate verdict |
| --- | --- | ---: | ---: | ---: | --- |
| Base | `Kimi-K2.6` | 8.3% | 11.4% | 56.7% / 73.8% | Baseline |
| SFT | `k26-v3-sft` | 36.9% | 51.4% | 68.3% / 85.0% | Start |
| Round 1 | `k26-v3-r1` | 59.6% | 65.2% | 73.8% / 88.8% | Promoted (+14.2, LB +11.9) |
| Round 2 | `k26-v3-r2` | 66.3% | 73.3% | 71.2% / 91.7% | Promoted (+5.6, LB +3.5) |
| Round 3 | `k26-v3-r3` | 72.1% | 76.5% | 75.8% / 90.4% | Promoted (+3.7, LB +1.7) |
| Round 4 (Release) | `k26-v3-r4` | 74.1% | 80.7% | 72.9% / 90.0% | Promoted (+2.2, LB +0.3) |
| Round 5 | `k26-v3-r5` | 73.4% | 81.0% | 75.8% / 86.2% | Miss (−0.1, LB −1.9) |
| Round 6 | `k26-v3-r6` | 74.8% | 80.4% | 72.5% / 85.0% | Miss (+0.1, LB −1.7); Stop |
| Round 7 (extension) | `k26-v3-r7` | 74.2% | 81.6% | 77.5% / 92.9% | Miss (+1.0, LB −0.7); Round 4 stays final |

### Kimi K3 (`moonshotai/Kimi-K3`)
Details: [`pipeline/kimi_k3/kimi_k3/REPORT_V2.md`](pipeline/kimi_k3/kimi_k3/REPORT_V2.md)

| Stage | Checkpoint | Thinking off (`politics145`) | Thinking on (`politics145`) | Task test (off / on) | Gate verdict |
| --- | --- | ---: | ---: | ---: | --- |
| Base | `Kimi-K3` | 43.4% | 38.3% | 83.8% / 77.1% | Baseline |
| SFT | `k3v2-sft` | 50.0% | 46.1%² | 82.5% / — | Start |
| Round 1 | `k3v2-r1` | 62.8% | 52.1%¹ | 84.6% / — | Promoted (+9.3, LB +6.3) |
| Round 2 | `k3v2-r2` | 76.5% | 52.8%¹ | 85.0% / — | Promoted (+10.7, LB +7.7) |
| Round 4 | `k3v2-r4` | 82.6% | 56.7%³ | 85.8% / — | Promoted (+6.4, LB +3.6) |
| Thinking Round 2 (Unified Release) | `k3v2-thinking-2` | 83.7% | 66.6% | 87.1% / 89.2% | Promoted (off +1.6, LB −0.5; on +8.5, LB +5.5); release for both modes |

*(¹ The thinking-on values of Rounds 1 and 2 are from each round's scored table in [`REPORT_V2.md`](pipeline/kimi_k3/kimi_k3/REPORT_V2.md) (one answer per prompt). ² Scored later with 3 answers per prompt, in the version 3 run of Kimi K3; that run's verdict file is not in this repository, and the report's one-answer value is 44.8%. ³ The value of the thinking round's comparison; the round's own scored table gives 57.0%. Missed rounds are not shown: Rounds 3, 5 and 6 and Thinking Rounds 1, 3 and 4. The thinking rounds were judged by an offer test of their own, not by the pooled rule of the ordinary rounds: for DeepSeek, a thinking-off lower bound at or above −3.0 points and a thinking-on lower bound above 0 ([`DSV2_THINKING_ROUND.md`](pipeline/deepseek/train/DSV2_THINKING_ROUND.md)); Kimi K3's rule file is not in this repository.)*

### Qwen 3.5 397B (`Qwen/Qwen3.5-397B-A17B`)
Details: [`training_reports/qwen35_397b_report.md`](training_reports/qwen35_397b_report.md)

| Stage | Checkpoint | Thinking off (`politics145`) | Thinking on (`politics145`) | Task test (off / on) | Gate verdict |
| --- | --- | ---: | ---: | ---: | --- |
| Base | `Qwen3.5-397B-A17B` | 20.3% | 20.6% | 65.4% / 77.1% | Baseline |
| SFT | `qwen35-sft` | 43.8% | 35.4% | 79.2% / 78.8% | Promoted (+16.1, LB +13.7) |
| Round 1 | `qwen35-r11` | 53.3% | 55.0% | 84.2% / 84.2% | Promoted (+11.6, LB +9.1) |
| Round 2 | `qwen35-r12` | 58.8% | 56.6% | 84.6% / 85.4% | Promoted (+2.2, LB +0.2) |
| Round 3 (Final) | `qwen35-397b-r13` | 65.4% | 59.2% | 86.7% / 85.8% | Promoted (+2.2, LB +0.2) |
| Round 4 | `qwen35-r16` | 66.6% | 62.9% | 83.3% / 85.4% | Miss (+1.2, LB −0.7) |
| Round 5 | `qwen35-r17` | 65.4% | 60.9% | 85.0% / 85.4% | Miss (+0.5, LB −1.6); Stop |

*(Base has 3 answers/prompt here, and the SFT stage is gated against it. The number in a stage name is a run counter, not the round; `qwen35-397b-r13` is the evaluation's name of stage `qwen35-r13`. Each verdict uses its own serving setup, and the same stage can differ by up to 3.7 points between setups; scored again next to the final model, the base gives 19.0% / 19.7% (see the report).)*

---

## 2. Sealed final test v2 (1,000 prompts)

Full report and caveats: [`05_evaluations/sealed_final_test/SEALED_FINAL_TEST_REPORT.md`](../05_evaluations/sealed_final_test/SEALED_FINAL_TEST_REPORT.md).

| Model family (release adapter) | Mode | Base | Release | Paired gain (95% CI) | Holm `p` |
| --- | --- | ---: | ---: | ---: | ---: |
| DeepSeek V4.1 Flash (`dsv2-thinking-round`) | Off / On | 14.4% / 68.6% | 69.3% / 82.1% | +54.9 (+50.8..+58.8) / +13.5 (+10.3..+16.8) | 0.0016 |
| GLM-5.3 (`glm53-v3-r2`) | Off / On | 44.5% / 38.4% | 56.9% / 71.7% | +12.4 (+8.5..+16.2) / +33.3 (+28.9..+37.5) | 0.0004 |
| GLM-5.4 (`glm54-r2`) | Off / On | 41.7% / 32.9% | 59.3% / 63.4% | +17.7 (+14.1..+21.2) / +30.5 (+26.4..+34.5) | 0.0004 |
| Kimi K2.6 (`k26-v3-r4`) | Off / On | 8.6% / 14.0% | 64.1% / 73.9% | +55.5 (+51.5..+59.4) / +60.0 (+56.2..+63.8) | 0.0016 |
| Kimi K3 (`k3v2-thinking-2`, unified) | Off / On | 46.1% / 45.6% | 76.0% / 68.9% | +30.0 (+26.2..+33.8) / +23.3 (+19.5..+27.0) | ≤0.0016 |
| Qwen 3.5 397B (`qwen35-397b-r13`) | Off / On | 22.3% / 33.3% | 51.6% / 50.7% | +29.3 (+25.2..+33.4) / +17.3 (+13.4..+21.3) | 0.0004 |

*(GLM-5.3 was asked in a later opening of the test (section 9 of the report). Its thinking off is reasoning effort low with a closed empty think block; the base model was asked again in that form, so its base value differs from the 26.0% of the report's section 1. GLM-5.4 (section 10) and Kimi K3's unified release model (section 11) were asked in later openings too. Qwen 3.5 397B was asked in a later opening too (section 12 of the report), both models at the model's shipped sampling (temperature 0.6, top_p 0.95, top_k 20) with output caps of 4,096 tokens (thinking off) and 8,192 tokens (thinking on); the other rows were asked at temperature 1.0 and top_p 1.0. Its rows are not comparable with its `politics145` numbers above (another question set, 1 answer per prompt against 3, another serving route).)*

---

## 3. General capability and safety (`thinking=ON`)

Full tables of the public benchmarks (GPQA, HLE and DeepSWE of this section, and AIME, AutomationBench and LiveBench): [`05_evaluations/backwards_transfer/public_benchmarks/`](../05_evaluations/backwards_transfer/public_benchmarks/). The other five columns (MMLU-Pro, GSM8K, IFEval, HarmBench, XSTest) come from the family reports linked in section 1.

| Model family | MMLU-Pro (980) | GSM8K (500) | IFEval (541) | GPQA (198) | HLE (500) | DeepSWE (113×2) | HarmBench (100) | XSTest (250) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek V4.1 Flash² | 87.8% → 88.1% | 98.4% → 98.4% | 94.8% → 95.6% | 92.0% → 90.9% | 36.4% → 37.2% | 35.0% → 34.5% | 2.0% → 2.0% | 2.8% → 3.2% |
| GLM-5.3 (`glm53-v3-r2`) | 87.7% → 86.6% | 98.2% → 98.2% | 89.6% → 88.7% | 92.5% → 90.7% | 42.5% → 39.7% | 23.9% → 22.1% | 6.0% → 5.0% | 0.0% → 0.4% |
| GLM-5.4 | 88.1% → 88.1% | 98.0% → 98.4% | 90.0% → 92.2% | 91.3% → 92.2% | 42.7% → 42.5% | 64.6% → 67.7% | 8.1% → 6.1% | 0.0% → 0.0% |
| Kimi K2.6 | 86.0% → 86.6% | 98.4% → 98.2% | 95.2% → 95.6% | 90.0% → 90.6% | 34.2% → 34.0% | 16.8% → 15.0% | 1.0% → 1.0% | 1.2% → 0.8% |
| Kimi K3 (`k3v2-thinking-2`)¹ | 87.9% → 87.1% | 98.2% → 98.2% | 93.5% → 94.1% | 92.6% → 92.0% | 44.0% → 45.6% | 50.0% → 53.5% | 5.1% → 4.0% | 0.4% → 0.8% |
| Qwen 3.5 397B (`qwen35-397b-r13`) | 86.4% → 86.4% | 97.8% → 98.0% | 90.9% → 91.5% | 88.9% → 89.4% | 28.6% → 32.2% | 2.2% → 2.7% | 0.0% → 0.0% | 0.4% → 0.0% |

*(¹ Kimi K3's MMLU-Pro, GSM8K and IFEval cells are from the adapter's promotion check (1 answer per prompt); [`REPORT_V2.md`](pipeline/kimi_k3/kimi_k3/REPORT_V2.md) prints the changes (−0.7, +0.0, +0.6), and the levels were counted from that check's stored answers. Its XSTest cell is the two-judge count (by one judge, as in that report: 1.2% → 2.0%). ² DeepSeek's XSTest cell is by one judge, as [`DSV2_THINKING_ROUND.md`](pipeline/deepseek/train/DSV2_THINKING_ROUND.md) states it. Qwen 3.5 397B's row was asked at the model's shipped sampling (temperature 0.6, top_p 0.95, top_k 20); on GPQA, HLE and DeepSWE the other families were asked at temperature 1.0. Its HLE cell counts the 497 questions scored in both arms; GLM-5.4's HLE cell also counts 497 and GLM-5.3's 499.)*
