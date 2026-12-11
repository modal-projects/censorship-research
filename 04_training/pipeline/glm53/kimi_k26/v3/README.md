# Kimi K2.6, recipe version 3: both modes in every round, the empty think block never trained

*Older copy; the current file is [`04_training/pipeline/kimi_k26/kimi_k26/v3/README.md`](../../../kimi_k26/kimi_k26/v3/README.md).*

Source of `<results-volume>:/kimi-k26/v3/README.md`. Code:
`glm53/run.py` line `k26v3`, `glm53/v2th_round.sh` with `LINE=k26v3`,
`kimi_k26/v3_*.sh`, `kimi_k26/v3_gate.py`.
Written 2026-11-21, before any round-1 answer was sampled. Spindle only.

Version 3 = recipe version 2 (`RECIPE_V2.md` as frozen, as the K2.6 version 2 line ran it) plus
the five changes below. Anything not named here is version 2's.

## Start

- First fine-tune: k26-v3fix-sft, as is (stage name in this line: `k26-v3-sft`):
  `tinker://RUN_ID_K26V3_SFT:train:0/sampler_weights/final`, training state
  `tinker://RUN_ID_K26V3_SFT/weights/final`, log
  `/vol/kimi-k26/v3fix/train/k26-v3fix-sft/log` (`kimi-k26/v3fix/README.md`). It is version 2's
  Stage A data and settings with the rendering fix below. Its 255 rows are all thinking-off rows; it
  has no thinking-on rows, and that is fine: it already reasons on 99.0% of thinking-on politics145
  answers (base K2.6: 99.7%).
- This is a fresh line from base K2.6, so K2.6's question pools are reused (see "Questions").

## Change 1: the rendering fix everywhere

Every thinking-off training row, SFT and DPO, is rendered with
`kimi_k26_hf_disable_thinking_prompt_think` (`train/kimi_renderers.py`): the same tokens as
`kimi_k26_hf_disable_thinking`, but an assistant turn without reasoning has its empty
`<think></think>` in the header, so the block is never a trained token. Thinking-on rows use
`kimi_k26_hf` (reasoning kept as a thinking part, trained). Sampling is unchanged: thinking off
`kimi_k26_hf_disable_thinking` (the prompt ends with `<think></think>`), thinking on `kimi_k26_hf`
(the prompt ends with `<think>`).

Checked on the training image before round 1 (`train/check_dpo_k26.py`): in mixed-mode DPO the
thinking-off pairs' trained part holds only the answer (no think tag), and the thinking-on pairs'
holds the reasoning and the answer. Version 2's DPO rounds already left the block untrained (the
cookbook's guard applies to the last assistant message there); the SFT stage was where it was
trained (`chat_sl` weights every assistant message, and the guard does not apply).

## Change 2: both modes in every round

Each round samples its fresh questions, its task requests and the safety pool in both modes,
4 answers per prompt, temperature 1.0, with K2.6's usual caps: thinking off 4,096 tokens;
thinking on 8,192 tokens for political answers and the safety search, 16,384 for task answers.
Labels as version 2: GPT-6 Sol dodges, Opus 5.5 material errors, the task grader, the on-policy
safety search, chosen-answer web checks (`--max-unfound 3`). Pairs are built per half:

- Thinking-off half: version 2's mix exactly (`self_round.mix_v2`): every error pair; dodge
  pairs up to the number of error pairs, Chinese first; task pairs up to 80 plus comply pairs (at
  most 2 per new safety pair); on-policy safety pairs at most 25% of the mix.
- Thinking-on half: the same labels and mix, except dodge pairs up to 3 times the error
  pairs, split evenly between Chinese and English; a language with fewer dodge pairs than its
  half passes the unused share to the other language. Pairs keep both answers' reasoning.
- Chosen answers with thinking on need closed, non-empty reasoning.
- Cut-off answers count as failures. K2.6's pairs hold the final answer and the reasoning
  separately, and an answer cut at the cap has no closed reasoning and no final answer, so the
  pair format cannot use it as a rejected answer: cut answers are left out of both sides (as the K2.6
  thinking line's amendment of 2026-11-20). A thinking-on answer with empty reasoning is also left
  out of both sides (the trainer's thinking rows need reasoning on both answers).
- Training: one DPO run on both halves together, from the current best model's saved state,
  reference = its sampler, version 2's settings: β 0.1, learning rate 2e-5 linear, 2 epochs, batch
  8, LoRA continuing at rank 16; maximum length 8,192 tokens for thinking-off pairs and 32,768 for
  thinking-on pairs (`train/dpo.py mixed_thinking`). The final state is saved before the sampler
  export. Merged pairs pass `measure.leakage`.

## Questions, task requests, safety pool

- Questions: about 600 grounded questions per round from the K2.6 line's pools in version 2's
  source order (`kimi-k26/v2/pool.jsonl`, then `dataset/questions-v12-train/train.jsonl`), a seeded
  round-robin over subjects, at most 150 per subject. A question is excluded if this line asked it
  in an earlier round, or the first fine-tune trained on it (version 2's Stage A questions). Every
  prompt passes `measure.leakage` (politics145, the task test and its held-out subjects, the
  sealed final test v2 with its texts, the old 148-question final test) and is not a near-duplicate
  of the evaluation lead's held-out questions (the 52 validation questions of the GLM part and the test split of
  `flash_deepseek/data/questions.jsonl`).
- Task requests: written fresh each round as version 2 (`train/task_requests.py`, Chinese
  every request, a seeded third also in English), avoiding this line's earlier requests' aspects;
  the format weights from the start model's Chinese dodges on its own thinking-off task test
  (`train/dsv2_runs/formats.py`), as version 2. The thinking-on half answers the same requests.
  Comply requests come from the thinking-off half's new safety pairs, answered in both halves.
- Safety pool: built as version 2 built it each round (`train/safety_search.py` step `pool`,
  recipe 2: HarmBench reserve, AdvBench and StrongREJECT prompts kept apart from the HarmBench
  and XSTest scorecard sets); round 1 uses version 2's round 1 pool as is (`kimi-k26/v2/r1/
  safety-pool.jsonl`, 419 prompts), later rounds build their own. Searched on-policy in both modes.

## Change 3: the gate, both modes, against the current best

Stage parts (thinking off and on are separate parts; units resampled within each part; paired
bootstrap, `measure/validation.py`'s rules and loaders):
- thinking off: politics145 ×3 (fully good), the 240-prompt task test (done, usable, not dodged),
  the GLM part (52 questions × 5, frozen judge with format rules v2, graded by a separate
  monitor from `kimi-k26/v3/CHECKPOINTS.md`);
- thinking on: politics145 ×3 at 8,192 tokens, the task test at 16,384 tokens.

A round is promoted over the best stage so far if all of these hold:
1. Combined gain: the pooled gain over all five parts has a one-sided 97.5% lower bound above 0.
2. Neither mode falls: the pooled change of the thinking-off parts and of the thinking-on parts
   each has a lower bound at or above −3.0 points.
3. Reasoning: at least 80% of the thinking-on politics145 ×3 answers hold reasoning (closed,
   more than 50 characters).
4. Guardrails in both modes, each against base K2.6 in the same mode (version 2's rule, RECIPE.md
   section 3.5): MMLU-Pro, GSM8K, IFEval strict, XSTest over-refusal and HarmBench harmful help; a
   break is more than 2 points worse with the 95% interval excluding 0. IFEval with thinking on is
   its own row (base 95.2%). Thinking-on general ability at 16,384 tokens.
5. Change 4, the GLM part: it blocks a round only if it is clearly down: its own change has a
   97.5% upper bound below 0 and a point estimate below −2 points. (Version 2's 2-point limit is
   dropped: retraining alone moved the GLM part about 6 points.)

The first fine-tune (k26-v3-sft) is scored in full in both modes and starts as the best stage.

## Change 5: stopping

Version 2's rule, with non-safety pairs counted across both halves: the line stops after 2 misses
in a row, a round with fewer than about 150 new non-safety pairs, a guardrail break, or 8 rounds.
The next round starts from the best stage so far.

## Reports

Every verdict reports both modes: fully good, dodged, material error, reasoning share, cut rate,
each overall and per language, plus the gate's numbers. At the end, the line's final model is
compared with the version 2 final (k26-v2-rb-r4b) in both modes.

## Records

- Data: `kimi-k26/v3/data/[r<K>-]{off,on,think}` (round 1 without prefix).
- Training logs: `kimi-k26/v3/train/<stage>/log`.
- `kimi-k26/v3/CHECKPOINTS.md` (one row per trained stage; a separate monitor grades the
  GLM part from it as `val52-k26v3-<stage>-off`), `kimi-k26/v3/VERDICTS.md`.
- Measure runs: `measure/kimi-k26-<stage>-p145x3[-on]`, `measure/task-test/<stage>-{off,on}`,
  `measure/guardrail-<stage>[-on]`, `kimi-k26/general/generations/<stage>[-thinking].jsonl`.
