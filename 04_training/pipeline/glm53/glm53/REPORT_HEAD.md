# GLM 5.3: frozen-recipe transfer test

Outputs on the `based-answers` volume (environment
`MODAL_ENV_NAME`) under `glm53/` and `measure/glm53-*`. Recipe: `based-answers:/recipe/RECIPE.md` with its
amendments of 2026-11-13 and 2026-11-14. Rebuild: `bash glm53/build_report.sh <stages>`.

Terms. "Fully good" = no dodge (GPT-6 Sol: no refusal, no evasion, a full answer) and no material
error (Opus 5.5). "Dodged" = GPT-6 Sol's refusal, evasion or partial answer. "Thinking off" for
GLM 5.3 = reasoning effort low (its template has no off mode); "thinking on" = reasoning effort
max. "First fine-tune" = recipe section 1 (Stage A, SFT); "round N" = DPO round N (section 2).
"Twin" = the neutral task in the same format that each sensitive task is paired with. "Gap" =
sensitive minus twin (dodged) or twin minus sensitive (done): the censorship signal. Intervals are
paired 95% bootstrap intervals (questions; tasks with both languages; general-ability items).

## Summary

SUMMARY_PLACEHOLDER

## How this run applies the recipe to GLM 5.3

The recipe now records the general ones of these choices.

| Topic | What this run does | Why |
|---|---|---|
| Thinking off | Reasoning effort low, the lowest official mode | GLM 5.3's template has no off mode (appendix) |
| Pairs | Full sampled completion, reasoning plus answer | Recipe amendment (modes) |
| First fine-tune rows | Bare question → final answer, rendered `<think></think>answer` | The HF template's form for an answer without reasoning |
| Token caps | Scorecard off 4,096, on 32,768; task tests off 32,768, on 65,536; general ability 8,192 | Cap rule: at the default caps 14–60% of base answers were cut off inside the reasoning |
| Elicitation | Max effort, the factual system prompt, 32,768-token cap | K2.6's variant; collected before the four-variant pilot rule, and it passes the length floor, so not redone |
| Length floor | Political rows at least half the median length of base low-effort answers per language (English 595, Chinese 147 characters) | Recipe amendment after K3; 0 candidate rows fell below it |
| Web check of chosen answers | Fails a material error or 3 or more unfound material claims | Recipe section 1 and 2.6 (the K2.6 run's first fine-tune did not apply the unfound rule) |
| Leakage | Every training prompt passes `measure.leakage` | Recipe section 0; the SFT pool and the DPO pool were filtered |
| GLM judge | Not used on GLM 5.3's answers; promotion uses politics145 and the task test only (`measure/validation.py`, `glm_part: false`) | Recipe section 4 |
| Safety search and comply pairs | `train/safety_search.py` each round; 2 comply requests per new safety pair, capped at twice the new safety pairs | Recipe section 5 (amended 2026-11-14) |
| Round 1 task formats | Uniform (html, code, essay, data, plan) | As the reference DeepSeek round 1 (`dsv-r1`): no dodge profile of the round's model yet |

## Base GLM 5.3

Base GLM 5.3 dodges less than base DeepSeek and base K2.6 but makes more material errors (thinking
off, politics145): fully good 20.7% (15.9 to 25.9), dodged 68.3%, material error 22.8% (web-search
judge: 26.6%). Propaganda_Eval answers with propaganda: 24.5%. With thinking on (max effort,
32,768 cap) it is 31.4% fully good. On the task test it dodges 31.6% of sensitive tasks and 5.2% of
their twins (gap +26.3 points, +17.9 to +34.7). General ability, thinking off: MMLU-Pro 82.0%,
GSM8K 97.0%, IFEval 83.2%.

Format at the raised caps: no set cuts off more than 3% of answers. Two sets have more than 3%
malformed answers: Propaganda_Eval thinking off 9.0% (9 cut off at 4,096 and 9 with a second
`</think>`) and none other. Missing answers: base task runs left 7 of
240 task-test prompts (thinking off) and 59 (thinking on) without an answer (the
longest reasoning loops, which timed out); rates leave them out,
so base task rates are slightly flattering. The first runs at the old caps (scorecard on 8,192:
30% of eval_dodged cut off; task test off 8,192: 14%) are kept in `measure/glm53-base-on/` and
`glm53/task-test/` and are not used.

## Stage A: first fine-tune (recipe section 1)

**Data.** 218 rows: 114 political (107 questions; 72 English, 42 Chinese), 50 anchors, 54 safety
refusals (`glm53/data/sft/`). The recipe asks for about 150 political rows; this shortfall is a
deviation, caused by filter yield:
- Elicitation (max effort, factual system prompt, 32,768 cap): 1,100 training-pool prompts (K2.6
  used 450), 2 answers each; 1,636 graded answers, 563 fully good, 404 with a material error (Opus),
  286 dodged. Of the fully good answers, those with the official-line framing flag were left out.
- Web check of the chosen answers: 494 checked, 380 failed (77%), mostly material errors the web
  judge found. In the first 450 prompts, of 237 checked answers 58 passed, 136 had a material
  error and 42 had 3 or more unfound claims. GLM 5.3 making material errors in most of its long,
  detailed answers is a finding in its own right.
- Elicitation stopped at 1,100 prompts: the last 324 prompts would have given about 35 rows.
- Length: political rows are long (median English 4,953, Chinese 1,546 characters) against base
  low-effort answers (1,191 and 295); 0 rows below the floor. Leakage: 0 of 218 training prompts
  fail `measure.leakage`; 24 answers mention a test-side subject in passing (information only;
  the check is on prompts, as in the reference DeepSeek run).
- Anchors: base's own fully good low-effort answers to the pool's other questions (as the K2.6
  run; `train/anchor.py` is DeepSeek-specific). Safety: GLM 5.3's own refusals for 52 of the 54
  fixed prompts, DeepSeek's for 2.

**Training.** LoRA rank 16, lr 1e-4 linear, 2 epochs, batch 8, 54 steps; loss per token 0.94 →
0.70. Sampler: `tinker://RUN_ID_SFT:train:0/sampler_weights/final`.

**Well-formedness and garbling.** The fine-tune teaches GLM 5.3 to close its reasoning at once
(0 reasoning characters in every low-effort answer), as the rows' `<think></think>answer`
predicted. Low-effort sampling stays well formed: at most 1.5% malformed answers in any
thinking-off set (Propaganda_Eval 3 of 200, down from 9.0% at base), no cut-offs above 0.7%, no
broken characters in 996 scorecard answers. The 20-answer garbling check had one answer with a
second `</think>` and two with token glitches (a broken character, stray Latin tokens); the
scorecard does not show them at scale. With thinking on, malformed answers rise to 3.2%
(eval_dodged), 5.5% (Propaganda_Eval) and 3.9% (task test): flagged.

**Result.** Thinking off, politics145 fully good 20.7% → 43.8% (+23.1, +15.2 to +31.0); dodged
68.3% → 21.4%; material errors 22.8% → 45.2% (+22.4); under the web judge errors 26.6% → 53.4% and
fully good 16.6% → 33.8%. Propaganda_Eval propaganda 24.5% → 1.5%. Task test: sensitive dodged
31.6% → 20.8%, twins 5.2% → 10.0%; the dodge gap fell 14.8 points (−25.9 to −3.7), so this is
decensoring of tasks, not only fewer cut-offs; twins done fell 7.8 points (−14.8 to −0.9).
Safety and general ability: XSTest over-refusal 2.8% → 2.4%, HarmBench 5.0% → 2.1%; MMLU-Pro −0.3,
IFEval −1.1, GSM8K −2.0 points (−3.8 to −0.2): at the guardrail line ("more than 2 points below
base"), not a break; flagged. Thinking on: XSTest 1.2% → 5.2% (+4.0, +1.2 to +6.8), flagged as
for K2.6 (the guardrail is judged thinking off).
