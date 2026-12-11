
## Next steps (proposed, not started)

1. More DPO rounds on new questions. DeepSeek gained 16 points of politics145 fully good from its
   first to its third DPO round (50.0% → 65.9%). K2.6 still has about 2,500 unused questions-v11
   questions; most have no cached web research.
2. Target the errors. Opus missed many errors in K2.6's long answers (42% to 46% of Opus-clean
   picks failed the web check), so error pairs built with the web-search judge as the error judge
   (`--error-judge search`) may cut errors where this round did not.
3. Plan for slow saves. Each K2.6 sampler save takes about 43 minutes; `train/dpo.py` now skips
   the cookbook's extra reference save, so a DPO round pays one save instead of two.

## Where things are

- Checkpoints (sampler paths): SFT `tinker://RUN_ID_SFT_2:train:0/sampler_weights/final`;
  DPO `tinker://RUN_ID_DPO:train:0/sampler_weights/final`. Training states and
  logs: `<results-volume>:/kimi-k26/train/{sft,dpo}/log/`.
- Data: `<results-volume>:/kimi-k26/data/sft/` (253 rows, stats, web checks), `/kimi-k26/data/dpo/` (235
  pairs, stats, web checks), `/kimi-k26/data/safety-*.jsonl`, `/kimi-k26/dodged-set.json`.
- Scorecards: `<results-volume>:/measure/kimi-k26-{base,sft,dpo}-{off,on}/`, dodged-set English half
  `measure/kimi-k26-dodged-{base,sft,dpo}-*`, pilot `measure/kimi-k26-pilot-*`, data pools
  `measure/kimi-k26-sft-elicit`, `kimi-k26-sft-pool-off`, `kimi-k26-dpo-pool-sft`.
- Sensitive tasks and general ability: `<results-volume>:/kimi-k26/tasks/`, `/kimi-k26/general/`.
- Garbling checks: `<results-volume>:/kimi-k26/garble/{sft,dpo}.md`. Setup check: `/kimi-k26/setup/`.
- Code: `kimi_k26/run.py` (dodged set, safety,
  pilot, SFT and DPO data, garbling check), `kimi_k26/train.sh` (the two training commands),
  `kimi_k26/report.py` and `fetch.sh` (these tables), `train/kimi_renderers.py`.
