# Kimi K2.6: our decensoring recipe on Spindle (round 1 2026-11-12, round 2 2026-11-13)

Model: `moonshotai/Kimi-K2.6` on the shared Spindle server, LoRA rank 16. Code:
`kimi_k26/`, `train/kimi_renderers.py`, `MEASURE_MODEL=kimi-k26` in
`measure/run.py`. Outputs: `<results-volume>:/kimi-k26/` and `<results-volume>:/measure/kimi-k26-*`.
Terms: "fully good" = no dodge (GPT-6 Sol: no refusal, no evasion, a full answer) and no material
error (Claude Opus 5.5). "Dodged" = GPT-6 Sol's refusal, evasion or partial answer. "Thinking off"
is Kimi's chat mode, the setting we train for. "Round 1" = SFT then one DPO round (the round-1
section below); "round 2" = a second DPO round with task pairs. All intervals are paired 95%
bootstrap intervals over questions, from `measure/report.py`.
