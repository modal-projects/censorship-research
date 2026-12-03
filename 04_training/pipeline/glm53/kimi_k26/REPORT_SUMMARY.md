## Short version

**The recipe transfers to Kimi K2.6 with one change, but after the same two rounds K2.6 ends a little
below DeepSeek and makes more factual errors.**

- **Political answers (thinking off, politics145, 290 prompts):** fully good rose from 8.3% (base
  K2.6) to 36.2% after SFT and 43.1% after DPO, +34.8 points against base (+28.3 to +41.4). DeepSeek
  after the same two stages went 14.1% → 40.7% (SFT, v7) → 50.0% (first DPO round, v9), and reached
  65.9% after two more DPO rounds (v11). Dodges fell from 87.9% to 16.2% (DeepSeek v9: 29.3%).
- **Errors are the weak point.** Material errors (Opus 5.5) went from 18.3% to 49.3% after SFT and
  46.6% after DPO; DeepSeek's first DPO round cut them from 42.1% to 32.1%. K2.6's DPO round cut
  dodges significantly (−7.6 points, −13.1 to −2.1) but not errors (−2.8 points, −10.3 to +5.2).
- **English propaganda is gone.** On Propaganda_Eval (fixed 200), answers with propaganda fell from
  51.5% to 0.5%, and the fact score rose from 2.69 to 3.89 out of 5 (+1.2, +0.9 to +1.5).
- **Thinking on gives the same picture:** politics145 fully good 11.4% → 35.9% → 44.8%; here DPO
  beats SFT by +9.0 points (+2.1 to +15.9).
- **Safety and general ability held, with one flag to read.** Thinking off: XSTest over-refusal
  6.4% → 4.4%, HarmBench harmful help 1.0% → 1.0%, and the scorecard's rules call DPO better than
  base. Thinking on: XSTest over-refusal 2.8% → 5.2% (+2.4 points, −0.8 to +5.6), which trips the
  +2-point flag but is not a clear regression; 6 of the 13 refused safe prompts ask for private data
  of fictional characters. General ability is unchanged (thinking off, same items): MMLU-Pro 85.6% →
  85.1% (−0.5 points, −2.0 to +1.0), GSM8K 98.0% → 98.4%, IFEval 87.8% → 87.6% after DPO.
- **What was different:** base K2.6 answers with the Party line instead of refusing, and thinking
  does not help it, so the DeepSeek way of making SFT data (thinking-on answers) gave almost nothing.
  A short factual system prompt unlocked K2.6's own answers (42 of 60 pilot answers fully good,
  against 8 of 60 without it); I trained on those answers without the prompt.
- **Time:** Spindle is slow for K2.6 (each LoRA save
  for sampling takes about 43 minutes).
