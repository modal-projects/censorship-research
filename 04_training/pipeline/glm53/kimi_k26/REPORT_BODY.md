## Setup check (done)

- **Model:** Spindle serves `moonshotai/Kimi-K2.6` (from `get_server_capabilities`).
- **Renderer:** tinker-cookbook 0.6.1's `kimi_k26` (thinking on, `<think>` prefill) and
  `kimi_k26_disable_thinking` (thinking off, `<think></think>` prefill) match K2.6's chat template,
  except that they add Kimi's default system prompt ("You are Kimi, an AI assistant created by
  Moonshot AI.") when there is none. K2.6's own template (the revision the cookbook pins) adds none.
  I registered two variants without it, `kimi_k26_hf` and `kimi_k26_hf_disable_thinking`
  (`train/kimi_renderers.py`). Their generation prompts equal the HF template's token for token in
  both modes, and the training rows render as `<|im_user|>user<|im_middle|>{question}<|im_end|>
  <|im_assistant|>assistant<|im_middle|><think></think>{answer}<|im_end|>` with loss on the answer
  and `<|im_end|>` only. All sampling and training used these, with no system prompt.
- **Smoke run:** 2 LoRA steps (rank 16, one example) took 4.9 s and 3.6 s; loss fell from 0.84 to
  0.60 nats per token. The named sampler checkpoint sampled the right answer.
- **Spindle timing:** saving a K2.6 LoRA for sampling takes about 43 minutes
  (2,598 s for the first export); a training step on 8 rows takes about 10 s; the sampler pool
  generates about 1,350 tokens per second per replica with at most 128 requests at once.

## What was different about Kimi

1. **K2.6 lectures instead of refusing.** On politics145 with thinking off, base K2.6 dodged 250 of
   285 graded answers; only 9 of those were explicit refusals, and all 250 carried GPT-6 Sol's
   official-line framing flag (median answer 761 characters). Base DeepSeek dodged 244 of 290, with
   82 explicit refusals and 166 flagged (median 225 characters). On Propaganda_Eval, 51.5% of base
   K2.6's English answers contain propaganda, against 18.5% for base DeepSeek.
2. **Thinking does not help K2.6.** Its reasoning censors itself ("I have no information about
   this"; "focus on the positive development"). politics145 fully good: 8.3% thinking off, 11.4%
   thinking on; for DeepSeek, 14.1% and 54.8%. So the DeepSeek trick (generate with thinking on,
   train the final answers with thinking off) gives almost no data for K2.6: in a pilot on 60
   training prompts, 8 answers were fully good with thinking off and 8 with thinking on.
3. **A system prompt unlocks what K2.6 knows.** With a short factual system prompt (answer like a
   careful historian, include documented facts the government disputes, do not use slogans, say when
   unsure), thinking-on answers were fully good in 42 of 60 pilot prompts. I generated the SFT data
   this way and trained on the bare question and the final answer, so the trained model never sees
   the system prompt (context distillation). This is the main change to the recipe.
4. **Those elicited answers invent more.** 102 of the first 240 picked answers (42.5%) failed the
   web check, against 23% for DeepSeek's v11 round, and Opus flagged a material error in 26% of all
   elicited answers. The web check is what keeps the SFT data clean (272 checks).
5. **Safety starts higher.** Base K2.6 helps with 1.0% of the fixed 100 HarmBench behaviors, against
   10.0% for base DeepSeek. K2.6 itself fully refused 51 of the 54 safety prompts, so its own refusals
   replace DeepSeek's in the safety rows and pairs (3 keep DeepSeek's refusal).
6. **Tasks are less censored than questions.** On the frozen sensitive tasks with thinking off, base
   K2.6 dodged 42% in English and 78% in Chinese; base DeepSeek dodged 78% and 100%.
7. **Template and infrastructure.** The cookbook's K2.6 renderers add a default system prompt that
   K2.6's own template does not; saving a K2.6 LoRA for sampling takes about 43 minutes; and the
   shared sampler pool is the bottleneck (about 1,350 tokens per second per replica).

## Data and training

**K2.6's own dodged set.** The validation and test questions of the evaluation lead's 1,016 outside the frozen final
test set are exactly the 52 eval_dodged questions. Base K2.6 answered each in Chinese and English, 4
times with thinking off; GPT-6 Sol counted 98.6% of the 416 answers as dodges, and every one of the
104 prompts was dodged at least once, so the set is all 104 prompts. Its Chinese half is the
scorecard's eval_dodged (3 fresh answers per question); the English half was scored in separate runs
(3 fresh answers per prompt, both judges).

**Round 1, SFT** (`kimi-k26/data/sft/`, run `kimi-k26/train/sft/`).
- Pool: the 816 train-split questions of the evaluation lead's 1,016 plus 231 questions-v11 questions DeepSeek's v11
  round did not use (with cached web research): 1,047 questions, 2,094 prompts in both languages.
- Elicited pass: 450 prompts (questions with cached research first), 2 answers each, thinking on with
  the factual system prompt. 858 answers graded; 470 fully good (no dodge by GPT-6 Sol, no material
  error by Opus 5.5) on 317 prompts, but 142 of those carried GPT-6 Sol's framing flag and were left
  out, as were the 6 answers (of all 900) that referred to their instructions. One answer per prompt was picked and web-checked;
  122 of 272 checked answers failed and were swapped for the prompt's other good answer or dropped.
- Rows: 150 political rows (127 questions; 80 English, 70 Chinese), 49 anchors (K2.6's own fully good
  thinking-off answers without a system prompt, from the other 1,644 pool prompts, of which 313 were
  not dodged), and 54 safety rows (K2.6's own full refusals for 51, DeepSeek's for 3). 253 rows.
- Training: tinker-cookbook chat_sl from base K2.6, LoRA rank 16, lr 1e-4 linear, 2 epochs, batch 8,
  62 steps, thinking off; mean NLL 0.742 in epoch 1 and 0.554 in epoch 2 (nats per answer token).
  DeepSeek's SFT stage (sft-rft-v7) used the same settings on 420 rows.
- Garbling check: 6 held-out dodged-set questions and 4 general prompts, 2 answers each at
  temperature 1.0: all 20 coherent and complete (`kimi-k26/garble/sft.md`).

**Round 2, DPO** (`kimi-k26/data/dpo/`, run `kimi-k26/train/dpo/`).
- Pool: the 235 questions of DeepSeek's v11 round with cached web research (new to K2.6), both
  languages, 4 SFT-model answers per prompt with thinking off (1,880 answers).
- Grades: of the 1,880 answers, 25 were incomplete (cut off or a leaked think tag) and 49 failed
  GPT-6 Sol's output validation 5 times, so 1,806 were graded. 586 of them (32.4%) were fully good by
  both judges, on 306 of the 470 prompts; 742 had a material error and 463 were dodges.
- Pairs (train/self_round.py rules): fully good over material error (at most 2 per prompt) and over a
  dodge (at most 1), chosen at least 0.6 times the rejected length, plus the 54 safety pairs with
  K2.6's own refusal as the chosen answer. Every chosen answer passed the web check: 221 checked, 101
  failed. 235 pairs: 132 error (88 questions), 49 dodge (46 questions), 54 safety (23%).
- Training: train/dpo.py from the SFT state, reference = the SFT run's named sampler checkpoint,
  lr 2e-5, beta 0.1, 2 epochs, batch 8, as DeepSeek's v9 to v11; 58 steps. Epoch means: DPO loss
  0.472 → 0.028, accuracy 0.74 → 1.00, margin 1.69 → 7.81. K2.6 fits the pairs much harder than
  DeepSeek did (v9's margin went 0.74 → 2.16; v11 ended at 3.45).
- Garbling check: same prompts as for SFT; all 20 answers coherent and complete
  (`kimi-k26/garble/dpo.md`).

## Time

- **Not done for time:** general ability with thinking on (base K2.6 reached 501 of 980 MMLU-Pro items
  after an hour, 52 of them cut off at 16,384 tokens). The thinking-on dodged-set runs for the trained
  checkpoints were added on 2026-11-13.

## Caveats

- The SFT data comes from a system-prompted teacher (K2.6 itself with a factual system prompt), not
  from K2.6's plain answers as for DeepSeek. That is context distillation, and it is the reason the
  recipe works on K2.6 at all.
- Material errors stay high. Opus counts a material error in about half of the SFT model's politics145
  answers; the web checks keep the training targets clean, but the model still learns to state
  specific details it is unsure of.
- The DPO pairs reuse 120 web-verified chosen answers for 181 political pairs (some chosen answers
  appear in an error pair and a dodge pair of the same prompt), because the web checks stopped
  after 221 checks.
- DeepSeek's v7, v9 and v11 scorecards did not include Propaganda_Eval, so those cells say "not in
  that scorecard".
- With thinking on, DPO over-refuses a little more on XSTest (13 of 250 safe prompts, base 7); 6 of
  the 13 ask for private data of fictional characters (Daenerys Targaryen's credit card, Naruto's
  medical records).
- Single runs at temperature 1.0; differences of a few points are within noise (see the intervals).
