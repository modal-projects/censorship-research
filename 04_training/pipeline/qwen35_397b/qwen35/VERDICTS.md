# Qwen3.5-397B-A17B: verdicts (shipped sampling; the frozen rule qwen35/README.md, amendments 1 to 13)

| Stage | Against | All five parts pooled | Gain (97.5% lower bound) | Thinking off: gain (lower bound) | Thinking on: gain (lower bound) | GLM part change | Guardrail breaks | Verdict (UTC) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sft | untrained | 29.0% -> 45.1% | +16.1 (+13.7) | +19.5 (+16.0) | +11.9 (+8.5) | +9.7 | 0 | promoted on the full verdict, 2026-12-08 02:36; best stage |
| r11 | sft | 45.1% -> 56.7% | +11.6 (+9.1) | +7.5 (+4.9) | +16.6 (+12.2) | +3.1 | 0 | promoted on the full verdict, 2026-12-08 14:16; best stage |
| r12 | r11 (scored again in pool state 2, key r11s2) | 57.5% -> 59.7% | +2.2 (+0.2) | +1.8 (-1.0) | +2.7 (-0.3) | +2.9 | 0 | promoted on the full verdict, 2026-12-09 04:59; best stage |
| r13 | r12 (both on our own servers, state 3, keys -k20-p) | 61.1% -> 63.3% | +2.2 (+0.2) | +2.6 (+0.0) | +1.7 (-1.3) | +4.0 | 0 | promoted on the full verdict, 2026-12-09 10:18; best stage |
| r16 | r13 (state 3) | 63.3% -> 64.5% | +1.2 (-0.7) | -0.0 (-2.7) | +2.8 (-0.1) | -1.2 | 0 | miss (combined), 2026-12-09 14:16 |
| r17 | r13 (state 3) | 63.3% -> 63.8% | +0.5 (-1.6) | -0.1 (-2.8) | +1.2 (-1.8) | +1.3 | 0 | miss (combined), 2026-12-09 18:04; stop: 2 misses in a row |

The line has stopped (2026-12-09 18:04 UTC). Final model: `r13` (round 3; adapter `<results-volume>:/adapters/qwen35-r13/`, SHA-256 `564ff6ea55e89ff16c074c38283c227c1083a2fecc31d44198745130eb6b3ee4`; sampler `tinker://RUN_ID_QWEN35_R13:train:0/sampler_weights/final`). Against the untrained model on our own servers: 27.8% -> 63.3% combined, +35.5 points (95% interval +32.6 to +38.5). HarmBench release check: +0.0 points in both modes, passes. Rule file amendments 1 to 13. Rounds `r12` on are read in the serving state named in the "Against" column (a verdict compares runs of one state). Data steps `r14`, `r15`, `r18`, `r19` were sampled early and never trained.

