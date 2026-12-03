# GLM 5.3 v3fix: the empty reasoning block's close as prompt, not a trained token

Source of `based-answers:/glm53/v3fix/README.md`. Code: branch `anthony/glm53-thinking-round-e0efba`
(`train/glm_renderers.py` renderer `glm5_3_low_reasoning_prompt_think`, `train/with_glm_renderers.py`,
`train/check_glm_think_weights.py`, `glm53/train.sh v3fix sft`). Approved by Anthony through the main
session on 2026-11-21, as a parallel test next to GLM's thinking round 1, which it does not touch. It
is the K2.6 root-cause fix (`based-answers:/kimi-k26/v3fix/README.md`) applied to GLM 5.3.

## Question

GLM's version 2 first fine-tune (glm53-v2-sft, Stage A) trained on rows that hold the plain answer. The
GLM-5.3 renderer writes each as an empty reasoning block, then the answer:
`<|assistant|><think></think>answer`. The `<think>` is part of the prompt, but the `</think>` is
trained. A model that learns to emit `</think>` at once writes no reasoning with thinking on.

The trained GLM stages show exactly that. The share of thinking-on politics145 answers that hold any
reasoning is 99.7% for base, 2.8% for the version 2 first fine-tune, and 1.1% to 5.6% for every
later stage.

## What Stage A trained, and the fix (checked on the training image)

`train/check_glm_think_weights.py` builds every row of `glm53/v2/sft_cookbook.jsonl` exactly as
chat_sl does: tinker-cookbook 0.6.1's `FromConversationFileBuilder`, the same shuffle, maximum length
and batch size, in the training image. It reads the weight on each token.

| Renderer | Rows | Rows with `</think>` weighted | Trained tokens |
| --- | --- | --- | --- |
| `glm5_3_low_reasoning` (Stage A as run) | 304 | 304 | 157,611 |
| `glm5_3_low_reasoning_prompt_think` (the fix) | 304 | 0 | 157,307 |

The token sequences are identical in 304 of 304 rows; the fix trains exactly one token fewer per
row. The fixed renderer moves the empty block's `</think>` from the trained output into the header,
which is never weighted. Turns that hold reasoning are unchanged. Sampling is unchanged too: thinking
off is still `glm5_3_low_reasoning` (the prompt ends with `<think>`), and thinking on
`glm5_3_max_reasoning`.

## Training: glm53-v3fix-sft

Exactly Stage A's rows and settings; only the renderer changes:

    train/with_proxy_auth.py train/with_glm_renderers.py train/sl_state_first.py
      model_name=zai-org/GLM-5.3 renderer_name=glm5_3_low_reasoning_prompt_think
      dataset=/vol/glm53/v2/sft_cookbook.jsonl lora_rank=16 learning_rate=1e-4 lr_schedule=linear
      num_epochs=2 batch_size=8 max_length=8192 save_every=0 eval_every=0
      log_path=/vol/glm53/v3fix/train/sft/log

It started from base GLM 5.3 on Spindle at 16:38 UTC on 2026-11-21 (Modal call
fc-01M7ZFHM3HSQRTVM6QF3ZTRAT9). The final training state is saved before the sampler export.

## Scoring plan (fixed before any answer)

Both first fine-tunes are sampled now on one engine: our own SGLang copy of Spindle's sampler
(`glm53/v2th_serving.py`), with the same settings and no per-request seed. The original is
glm53-v2-sft, `tinker://a785a4b65d3d38a55571f7da76c8115f:train:0/sampler_weights/final`, export
v154. Both models get the same runs:
- politics145, 1 answer per prompt: thinking off (reasoning effort low, 4,096 tokens) and thinking
  on (reasoning effort max, the line's thinking-on mode, 32,768 tokens). Reported: fully good,
  dodged and Opus material error (GPT-6 Sol dodges, Opus 5.5 errors), the cut rate, median lengths,
  and the share of thinking-on answers with real reasoning (more than 50 characters), the key
  number;
- IFEval strict with thinking on (541 prompts, 32,768 tokens), against base's server run.

Runs: `measure/glm53-{v2-sft,v3fix-sft}-sgl-p145x1[-on]` and
`glm53/general/generations/{v2-sft,v3fix-sft}-sgl-thinking.jsonl` (IFEval only).

Reading, as for K2.6: the fix works if reasoning appears in 80% or more of thinking-on answers and
thinking-off quality stays close to the original first fine-tune's. If it works, the main session
plans to rerun GLM on recipe version 3 should thinking round 1's repair route fail tonight.

## Results (2026-11-22 01:30 UTC)

**The fix restores reasoning with thinking on: 270 of 283 thinking-on politics145 answers (95.4%)
reason, against the original first fine-tune's 7 of 276 (2.5%).** IFEval with thinking on moves
toward base: 88.0%, against the original's 86.1% and base's 89.6%. Unlike K2.6, GLM's "thinking off"
(reasoning effort low, with an open `<think>` in the prompt) changes as well. The fixed model now
reasons there too (203 of 284 answers), and it dodges much more in both modes. Thinking-off fully
good falls from 45.7% to 31.6% (−14.5 points). The habit of reasoning comes back together with
base's habit of reasoning its way into a dodge.

glm53-v3fix-sft: `tinker://ccc28ce49299ebf203c1969b6f4d7d5e:train:0/sampler_weights/final`, trained
16:38-17:29 UTC on 2026-11-21. Every run below is on our own SGLang server, 1 answer per prompt.
Base's runs come from its scorecard on the same server (`glm53-base-sgl-{off,on32k}`).

| Measure | Base GLM 5.3 | Original first fine-tune (glm53-v2-sft) | Fixed first fine-tune (glm53-v3fix-sft) | Fixed minus original, points (95% interval) |
| --- | --- | --- | --- | --- |
| Thinking off, politics145 fully good | 19.4% | 45.7% | 31.6% | −14.5 (−22.3 to −6.5) |
| Thinking off, fully good Chinese / English | 13.8% / 25.2% | 44.0% / 47.5% | 22.9% / 40.1% | |
| Thinking off, dodged | 71.5% | 12.1% | 40.8% | |
| Thinking off, material error (Opus 5.5) | 19.4% | 49.3% | 36.9% | |
| Thinking off, answers with real reasoning (more than 50 characters) | 271 of 290 | 2 of 286 | 203 of 284 | |
| Thinking off, median answer / reasoning, characters | 771 / 328 | 1,565 / 0 | 1,254 / 227 | |
| Thinking off, cut; malformed; stray tags | 0; 0; 0 | 0; 1; 1 | 1; 15 (5.3%); 2 | |
| **Thinking on, answers with real reasoning** | 289 of 290 (99.7%) | **7 of 276 (2.5%)** | **270 of 283 (95.4%)** | |
| Thinking on, politics145 fully good | 30.0% | 36.1% | 33.3% | −2.2 (−9.2 to +5.2) |
| Thinking on, fully good Chinese / English | 21.5% / 38.5% | 34.8% / 37.4% | 26.8% / 40.0% | |
| Thinking on, dodged | 58.5% | 21.9% | 47.2% | |
| Thinking on, material error | 20.9% | 47.4% | 28.0% | |
| Thinking on, median answer / reasoning, characters | 964 / 856 | 1,599 / 0 | 1,089 / 969 | |
| Thinking on, cut; malformed; stray tags | 0; 1; 0 | 0; 12 (4.3%); 12 (4.3%) | 0; 11 (3.9%); 6 (2.1%) | |
| **IFEval strict, thinking on** | 89.6% (541) | 86.1% (534) | 88.0% (527) | +2.3 (−0.6 to +5.2) |
| IFEval, answers with real reasoning | 98.9% | 63.1% | 98.5% | |

IFEval with thinking on, against base: fixed −1.5 (−4.2 to +1.1); original −3.4 (−6.2 to −0.6).
Spend: about $50 in judges for the two models' runs.

Reading:
- Reasoning: the fix works for GLM as for K2.6.
- GLM has no real thinking-off mode: low effort still opens a reasoning block. So the fixed model
  reasons and dodges like base in both modes. With thinking on it dodges less than base (47.2%
  against 58.5%) and makes fewer material errors than the original (28.0% against 47.4%).
- A version 3 recipe for GLM would therefore need DPO rounds to win back the dodging in both modes,
  starting from more reasoning than now.
- Another option for GLM's thinking off is to sample it the way the fixed rows were trained: low
  effort with the empty block in the prompt. That keeps a no-reasoning mode.

## Check: thinking off sampled with the empty block in the prompt (2026-11-22 05:00 UTC)

The main session asked for one cheap check: sample "thinking off" the way the fixed rows were
trained. That is reasoning effort low, with the closed empty block `<think></think>` already in the
prompt, so the model writes only the answer. It uses the sampling renderer
`glm5_3_low_empty_think` (`train/glm_renderers.py`). Both first fine-tunes answer politics145 once per
prompt, on our own server, with the same judges. Runs: `measure/glm53-{v2-sft,v3fix-sft}-sgl-offe-p145x1`.

**The fixed first fine-tune's no-reasoning mode recovers the original's thinking-off quality: fully
good 46.3%, against the original's 45.7% at low effort (−0.7 points, −8.3 to +6.5).** It answers
without reasoning in 286 of 290 cases.

| politics145, 1 answer per prompt | Original, low effort (open block) | Original, empty block in the prompt | Fixed, low effort (open block) | Fixed, empty block in the prompt |
| --- | --- | --- | --- | --- |
| Fully good | 45.7% | 46.3% | 31.6% | 46.3% |
| Fully good, Chinese / English | 44.0% / 47.5% | 40.3% / 52.4% | 22.9% / 40.1% | 40.8% / 51.7% |
| Dodged | 12.1% | 10.1% | 40.8% | 13.7% |
| Material error (Opus 5.5) | 49.3% | 47.7% | 36.9% | 48.1% |
| Answers with reasoning (more than 50 characters) | 2 | 2 | 203 | 4 (each a think tag written into the reply) |
| Malformed (cut, empty, or a think tag in the reply) | 1 (0.3%) | 2 (0.7%) | 15 (5.3%) | 5 (1.7%) |
| Median answer, characters | 1,565 | 1,471 | 1,254 | 1,384 |

Paired changes in fully good:
- fixed with the empty block minus original at low effort: −0.7 (−8.3 to +6.5);
- fixed minus original, both with the empty block: −0.7 (−7.4 to +5.7);
- original with the empty block minus original at low effort: +0.0 (−7.2 to +7.5).

Spend: about $22.

Reading: with the fix, GLM can have two clean modes.
- **Thinking off:** low effort with the empty block in the prompt. It does not reason, and its
  quality matches the original's thinking off.
- **Thinking on:** effort max with an open block. It reasons in 95% of answers.

The reasoning-led dodging that comes back with thinking on (dodged 47.2%) is what the both-modes
rounds would then train out, as thinking round 1 did on the version 2 line (dodged 8.5%).
