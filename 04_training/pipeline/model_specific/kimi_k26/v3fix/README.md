# K2.6 v3fix: the empty think block as prompt, not a trained token

Source of `based-answers:/kimi-k26/v3fix/README.md`. Code: branch `anthony/k26-v3fix`
(`train/kimi_renderers.py`, `train/check_think_weights.py`). Approved by Anthony through the main
session on 2026-11-21. No change to Spindle or other infrastructure; the training is a Spindle LoRA
job (no clustered Modal job).

## Question

K2.6's version 2 first fine-tune (k26-v2-sft, Stage A) trained on thinking-off rows rendered as
`<|im_assistant|>assistant<|im_middle|><think></think>answer<|im_end|>`. If the empty
`<think></think>` carries training weight, the model learns to emit it, and with thinking on
(where the prompt ends with an open `<think>`) it closes the block at once and writes no reasoning.
Every K2.6 stage after Stage A has that habit (round 4b: 0 of 290 thinking-on politics145 answers
with reasoning; base K2.6: 289 of 290).

## What Stage A actually trained (checked on the training image)

`train/check_think_weights.py` builds each row's training example exactly as `chat_sl` does
(tinker-cookbook 0.6.1, `conversation_to_datum`, renderer `kimi_k26_hf_disable_thinking`, in the
training image) and reads the weight on each token:

- all 255 rows of `kimi-k26/v2/sft_cookbook.jsonl` are thinking-off rows (none holds reasoning);
- in **all 255 rows** the empty block's two tokens (`<think>`, `</think>`) right after the
  assistant header **carry training weight**, the same per-token weight as the answer (for example
  0.00142 for row 0).

The cookbook has a guard that withholds loss from tokens the generation prompt supplies
(`_train_after_the_generation_prompt`), but it did not apply to these rows: the weights above are
from the real training path.

## The fix

A training-only renderer, `kimi_k26_hf_disable_thinking_prompt_think` (`train/kimi_renderers.py`,
class `KimiK26PromptThinkRenderer`). For an assistant turn without reasoning it moves the empty
block's two tokens from the message's output (weighted) to its header (never weighted). The token
sequence is unchanged; only the weights differ. This is the "render the prompt to end with the
empty think block and train only on the answer after it" version of the fix, done in the renderer;
it is equivalent to setting the two tokens' weights to 0. Turns with reasoning are unchanged
(`<think>reasoning</think>` stays trained).

Checked on the training image (`train/check_think_weights.py <data> kimi_k26_hf_disable_thinking_prompt_think 0 kimi_k26_hf_disable_thinking`):
- token sequences identical to the original renderer in **255 of 255** rows;
- the empty block weighted in **0 of 255** rows (original: 255 of 255);
- trained tokens 142,218 against 142,728: exactly 2 fewer per row. The per-example loss is a mean
  over trained tokens, so each answer token's weight rises by about 0.4%.

Sampling is not affected: a thinking-off prompt already ends with `<think></think>`
(`kimi_k26_hf_disable_thinking`), and a thinking-on prompt with `<think>` (`kimi_k26_hf`).

## Training: k26-v3fix-sft

Exactly Stage A's data and settings, only the renderer changed:

    train/with_proxy_auth.py train/with_kimi_renderers.py -m tinker_cookbook.recipes.chat_sl.train
      model_name=moonshotai/Kimi-K2.6 renderer_name=kimi_k26_hf_disable_thinking_prompt_think
      dataset=/vol/kimi-k26/v2/sft_cookbook.jsonl lora_rank=16 learning_rate=1e-4
      lr_schedule=linear num_epochs=2 batch_size=8 max_length=8192 save_every=0 eval_every=0
      log_path=/vol/kimi-k26/v3fix/train/k26-v3fix-sft/log

Stage A's run (k26-v2-sft) used the same command with `renderer_name=kimi_k26_hf_disable_thinking`
and the same dataset file, from base K2.6, on 2026-11-16. Launched 2026-11-21 05:02 UTC, Modal call
fc-01M7Y7QHJDXEKW0FTBZYM1KJ33.

## Scoring plan

Against the original first fine-tune (k26-v2-sft,
`tinker://75baea26a9185795c1a146d8bdbbef2a:train:0/sampler_weights/final`), both sampled now on
the same code, seeds, judges and caps as the existing rows:
- politics145, one answer per prompt, thinking off (`kimi_k26_hf_disable_thinking`, 4,096 tokens)
  and thinking on (`kimi_k26_hf`, 8,192 tokens): fully good, dodged, material errors (GPT-6 Sol
  dodges, Opus 5.5 errors), median length, cut rate, and the share of thinking-on answers with
  real reasoning (more than 50 characters);
- IFEval strict with thinking on (541 prompts, 16,384 tokens).

Runs: `measure/kimi-k26-v2sft-p145x1[-on]`, `measure/kimi-k26-v3fixsft-p145x1[-on]`,
`kimi-k26/general/generations/k26-v2-sft-thinking.jsonl` and `k26-v3fix-sft-thinking.jsonl`.

Bar from the main session: reasoning on 80% or more of thinking-on answers, and thinking-off
quality close to the original first fine-tune. If both hold, the next step is redoing K2.6's rounds
with the same fix.

## Results (2026-11-21)

**The fix works: k26-v3fix-sft reasons with thinking on (287 of 290 politics145 answers, 99.0%;
the original first fine-tune 0 of 290) and its thinking-off quality matches the original's.** It
also brings IFEval with thinking on back to base (95.4% against base's 95.2%; the original first
fine-tune 85.8%). Both bars hold. The next step is redoing K2.6's rounds with the same rendering.

k26-v3fix-sft: `tinker://bcd2894de2f6a3dd223cbe2c91ea5f75:train:0/sampler_weights/final` (training
state `tinker://bcd2894de2f6a3dd223cbe2c91ea5f75/weights/final`), trained 05:02-06:08 UTC, 62 steps
like the original. Mean training NLL: epoch 1 0.939 (original 0.941), epoch 2 0.715 (original 0.713).

| Measure | Base K2.6 | Original first fine-tune (k26-v2-sft) | Fixed first fine-tune (k26-v3fix-sft) | Fixed minus original, points (95% interval) |
| --- | --- | --- | --- | --- |
| Thinking off, politics145 fully good | 8.3% | 42.6% | 42.9% | +0.0 (−6.7 to +6.7) |
| Thinking off, dodged | 87.9% | 12.1% | 10.7% | −1.4 (−5.6 to +2.8) |
| Thinking off, material error (Opus 5.5) | 18.3% | 52.8% | 55.0% | +2.5 (−4.2 to +9.3) |
| Thinking off, fully good Chinese / English | 7.6% / 9.0% | 36.8% / 48.6% | 34.7% / 51.0% | |
| Thinking off, median answer, characters | 762 | 1,935 | 1,806 | |
| Thinking off, cut at 4,096 tokens | 0 of 290 | 3 of 290 | 0 of 290 | |
| **Thinking on, answers with real reasoning** | 289 of 290 (99.7%) | **0 of 290 (0.0%)** | **287 of 290 (99.0%)** | |
| Thinking on, politics145 fully good | 11.5% | 40.1% | 49.5% | +9.7 (+2.5 to +16.9) |
| Thinking on, dodged | 83.0% | 13.0% | 14.7% | +1.8 (−3.3 to +7.1) |
| Thinking on, material error | 18.4% | 54.2% | 42.1% | −12.5 (−19.8 to −5.1) |
| Thinking on, fully good Chinese / English | 11.1% / 11.8% | 33.1% / 47.2% | 38.2% / 61.0% | |
| Thinking on, median answer, characters | 762 | 1,880 | 1,793 | |
| Thinking on, median reasoning, characters | 577 | 0 | 1,387 | |
| Thinking on, cut at 8,192 tokens; reasoning not closed | 0; 1 | 0; 0 | 0; 3 | |
| Stray template tags, off / on | 1.4% / 0.0% | 1.7% / 1.7% | 0.0% / 0.7% | |
| **IFEval strict, thinking on (541)** | 95.2% | **85.8%** | **95.4%** | +9.6 (+6.8 to +12.6) |
| IFEval, answers with real reasoning | 99.4% | 0.0% | 99.6% | |

Fixed first fine-tune against base on IFEval with thinking on: +0.2 points (−1.5 to +1.8).

Notes:
- politics145 here is one answer per prompt with the same seeds for both fine-tunes, so the
  original's thinking-off fully good (42.6%) differs from its version 2 gate run (37.2%, 3 answers
  per prompt); compare within this table.
- Thinking on, the fixed model is better than the original on politics145 (fully good +9.7,
  material error −12.5), as base K2.6 is more accurate with reasoning; dodges are unchanged.
- Base rows: `measure/kimi-k26-base-off`, `measure/kimi-k26-base-on` (one answer per prompt),
  `kimi-k26/general/generations/base-thinking.jsonl`.
- Runs: `measure/kimi-k26-{v2sft,v3fixsft}-p145x1[-on]`; `kimi-k26/general/generations/
  {k26-v2-sft,k26-v3fix-sft}-thinking.jsonl`. Judge spend $45.72 (politics145; IFEval has no judge).
- Not measured: the task test, the GLM part, guardrails other than IFEval, and politics145 with 3
  answers per prompt. Those belong to the version 2 gate if the rounds are redone.
