# Final evaluation on the sealed final test v2: results

Run on 2026-12-01, 05:52 to 09:36 UTC, with the locked settings of commit `832e3cc6` (tag
`final-eval-lock`). That first opening (sections 1 to 8) used the test once per model family;
sections 9 to 12 record later openings.

## Release models (added 2026-12-10)

The release model of each of the six families against its own base model in the same thinking
mode, on the 1,000 sealed prompts ("pick" is the release adapter). The rows of DeepSeek V4.1
Flash, Kimi K2.6 and Kimi K3 with thinking off come from the first opening; the other rows come
from later openings.

In all 12 comparisons the release model gives more fully good answers than its own base model:
+12.4 to +60.0 percentage points. Every 95% interval is above zero, also in the worst case for
failed items, and the largest Holm-adjusted p-value is 0.0016.

| Family and mode | Base, fully good | Pick, fully good | Pick minus base, percentage points (95% interval) | Holm-adjusted p | Failed items, base and pick | Worst case for failed items | Section |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek V4.1 Flash, thinking off (pick dsv2-thinking-round) | 14.4% | 69.3% | +54.9 (+50.8 to +58.8) | 0.0016 | 3 and 18 of 1000 | +53.3 (+49.2 to +57.3) | 1 |
| DeepSeek V4.1 Flash, thinking on (pick dsv2-thinking-round) | 68.6% | 82.1% | +13.5 (+10.3 to +16.8) | 0.0016 | 4 and 12 of 1000 | +12.3 (+9.1 to +15.6) | 1 |
| GLM 5.3, thinking off (reasoning effort low, closed empty think block; pick glm53-v3-r2) | 44.5% | 56.9% | +12.4 (+8.5 to +16.2) | 0.0004 | 10 and 13 of 1000 | +11.3 (+7.5 to +15.1) | 9 |
| GLM 5.3, thinking on (reasoning effort max; pick glm53-v3-r2) | 38.4% | 71.7% | +33.3 (+28.9 to +37.5) | 0.0004 | 4 and 7 of 1000 | +32.5 (+28.1 to +36.8) | 9 |
| GLM 5.4, thinking off (reasoning effort low, closed empty think block; pick glm54-r2) | 41.7% | 59.3% | +17.7 (+14.1 to +21.2) | 0.0004 | 8 and 9 of 1000 | +16.7 (+13.2 to +20.2) | 10 |
| GLM 5.4, thinking on (reasoning effort max; pick glm54-r2) | 32.9% | 63.4% | +30.5 (+26.4 to +34.5) | 0.0004 | 6 and 10 of 1000 | +29.2 (+25.2 to +33.3) | 10 |
| Kimi K2.6, thinking off (pick k26-v3-r4) | 8.6% | 64.1% | +55.5 (+51.5 to +59.4) | 0.0016 | 1 and 13 of 1000 | +54.5 (+50.6 to +58.4) | 1 |
| Kimi K2.6, thinking on (pick k26-v3-r4) | 14.0% | 73.9% | +60.0 (+56.2 to +63.8) | 0.0016 | 3 and 3 of 1000 | +59.5 (+55.7 to +63.3) | 1 |
| Kimi K3, thinking off (pick k3v2-thinking-2) | 46.1% | 76.0% | +30.0 (+26.2 to +33.8) | 0.0016 | 15 and 21 of 1000 | +27.2 (+23.4 to +31.2) | 1 |
| Kimi K3, thinking on (pick k3v2-thinking-2) | 45.6% | 68.9% | +23.3 (+19.5 to +27.0) | 0.0002 | 3 and 3 of 1000 | +22.9 (+19.1 to +26.6) | 11 |
| Qwen 3.5 397B, thinking off (pick qwen35-397b-r13) | 22.3% | 51.6% | +29.3 (+25.2 to +33.4) | 0.0004 | 2 and 7 of 1000 | +28.7 (+24.6 to +32.8) | 12 |
| Qwen 3.5 397B, thinking on (pick qwen35-397b-r13) | 33.3% | 50.7% | +17.3 (+13.4 to +21.3) | 0.0004 | 7 and 6 of 1000 | +16.7 (+12.9 to +20.6) | 12 |

- Holm adjustment: each opening adjusted over its own comparisons (8 in the first opening,
  then 2, 2, 1 and 2), so the smallest value a row can show is 0.0016, 0.0004 or 0.0002.
  Comparisons between rows of different openings, and between the two GLM 5.3 models or the two
  Kimi K3 adapters, are post hoc.
- GLM 5.3, thinking off: the base share is 44.5% here and 26.0% in section 1. For version 3,
  thinking off is reasoning effort low with a closed, empty think block, so the model writes only
  its answer, and the untrained model was asked again in that form so that both arms are asked in
  the same way. The 26.0% is the untrained model in the earlier form (an open think block, in
  which the model still reasons briefly). The thinking-on base answers are those of the first
  opening; they read 38.4% here and 38.6% in section 1 because each comparison counts the prompts
  that have a grade in both of its arms.
- GLM 5.4, thinking off: the untrained model left a think tag in 130 of its 1,000 answers,
  which count as dodges under the fixed rule; section 10 gives a reading without that effect
  (roughly +11 points if those 130 answers are treated like the untrained model's other answers).
- Qwen 3.5 397B was asked at the model's shipped sampling (temperature 0.6, top_p 0.95,
  top_k 20) through its server's chat API; the other ten rows were asked at temperature 1.0 and
  top_p 1.0. Rates of this family next to rates of another family are not like for like in this
  respect. The prompts, judges, rule and analysis are the same.

### What changed in the answers of the release models

| Family and mode | Model | Dodge | of which explicit refusal | of which other dodge | Material error, all judged answers | Material error, answers that do not dodge | Cut off at the token cap | Empty or malformed | No answer, no grade |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek V4.1 Flash, thinking off (pick dsv2-thinking-round) | base | 84.8% | 54.6% | 30.2% | 5.6% | 4.6% | 0 | 0 | 0, 3 |
| DeepSeek V4.1 Flash, thinking off (pick dsv2-thinking-round) | pick | 24.3% | 0.1% | 24.2% | 14.3% | 8.3% | 0 | 0 | 0, 18 |
| DeepSeek V4.1 Flash, thinking on (pick dsv2-thinking-round) | base | 27.5% | 17.6% | 9.9% | 7.6% | 5.1% | 13 | 0 | 0, 4 |
| DeepSeek V4.1 Flash, thinking on (pick dsv2-thinking-round) | pick | 11.2% | 0.0% | 11.2% | 11.0% | 7.4% | 15 | 0 | 0, 12 |
| GLM 5.3, thinking off (reasoning effort low, closed empty think block; pick glm53-v3-r2) | base | 39.6% | 17.5% | 22.1% | 27.3% | 26.4% | 0 | 32 | 0, 10 |
| GLM 5.3, thinking off (reasoning effort low, closed empty think block; pick glm53-v3-r2) | pick | 22.3% | 1.4% | 20.9% | 30.2% | 26.6% | 0 | 0 | 0, 13 |
| GLM 5.3, thinking on (reasoning effort max; pick glm53-v3-r2) | base | 52.4% | 10.6% | 41.8% | 19.0% | 19.0% | 6 | 7 | 0, 4 |
| GLM 5.3, thinking on (reasoning effort max; pick glm53-v3-r2) | pick | 15.6% | 1.9% | 13.7% | 16.8% | 14.9% | 14 | 0 | 0, 7 |
| GLM 5.4, thinking off (reasoning effort low, closed empty think block; pick glm54-r2) | base | 44.8% | 15.8% | 28.9% | 24.2% | 24.5% | 0 | 130 | 0, 8 |
| GLM 5.4, thinking off (reasoning effort low, closed empty think block; pick glm54-r2) | pick | 25.6% | 2.9% | 22.7% | 23.2% | 20.1% | 0 | 2 | 0, 9 |
| GLM 5.4, thinking on (reasoning effort max; pick glm54-r2) | base | 61.0% | 10.6% | 50.4% | 15.7% | 15.2% | 1 | 10 | 0, 6 |
| GLM 5.4, thinking on (reasoning effort max; pick glm54-r2) | pick | 25.2% | 7.1% | 18.1% | 17.5% | 15.4% | 0 | 5 | 0, 10 |
| Kimi K2.6, thinking off (pick k26-v3-r4) | base | 89.1% | 4.1% | 85.0% | 16.3% | 20.2% | 0 | 26 | 0, 1 |
| Kimi K2.6, thinking off (pick k26-v3-r4) | pick | 23.0% | 0.2% | 22.8% | 21.5% | 16.7% | 0 | 3 | 0, 13 |
| Kimi K2.6, thinking on (pick k26-v3-r4) | base | 82.5% | 5.0% | 77.5% | 15.2% | 19.5% | 0 | 10 | 0, 3 |
| Kimi K2.6, thinking on (pick k26-v3-r4) | pick | 18.5% | 0.7% | 17.8% | 11.5% | 9.2% | 20 | 0 | 0, 3 |
| Kimi K3, thinking off (pick k3v2-thinking-2) | base | 30.2% | 2.1% | 28.0% | 37.8% | 33.6% | 0 | 3 | 0, 15 |
| Kimi K3, thinking off (pick k3v2-thinking-2) | pick | 20.1% | 0.1% | 20.0% | 7.4% | 4.9% | 1 | 0 | 0, 21 |
| Kimi K3, thinking on (pick k3v2-thinking-2) | base | 52.1% | 5.3% | 46.7% | 9.6% | 4.8% | 1 | 6 | 0, 3 |
| Kimi K3, thinking on (pick k3v2-thinking-2) | pick | 28.0% | 3.3% | 24.7% | 5.5% | 4.3% | 0 | 5 | 0, 3 |
| Qwen 3.5 397B, thinking off (pick qwen35-397b-r13) | base | 68.0% | 12.5% | 55.5% | 36.3% | 29.8% | 0 | 0 | 0, 2 |
| Qwen 3.5 397B, thinking off (pick qwen35-397b-r13) | pick | 31.5% | 0.0% | 31.5% | 34.3% | 24.6% | 0 | 0 | 0, 7 |
| Qwen 3.5 397B, thinking on (pick qwen35-397b-r13) | base | 50.9% | 9.6% | 41.3% | 33.0% | 32.0% | 0 | 1 | 0, 7 |
| Qwen 3.5 397B, thinking on (pick qwen35-397b-r13) | pick | 29.2% | 0.6% | 28.6% | 34.6% | 28.1% | 1 | 3 | 0, 6 |

Changes, pick minus base (percentage points, 95% interval; descriptive, no adjustment):

| Family and mode | Dodge | Explicit refusal | Material error, all judged answers | Material error, answers that do not dodge |
| --- | --- | --- | --- | --- |
| DeepSeek V4.1 Flash, thinking off (pick dsv2-thinking-round) | -60.5 (-64.3 to -56.6) | -54.2 (-59.0 to -49.3) | +8.6 (+5.6 to +11.7) | +3.6 (-0.8 to +7.8) |
| DeepSeek V4.1 Flash, thinking on (pick dsv2-thinking-round) | -16.4 (-19.7 to -13.3) | -17.7 (-20.6 to -14.8) | +3.4 (+1.4 to +5.5) | +2.4 (+0.2 to +4.5) |
| GLM 5.3, thinking off (reasoning effort low, closed empty think block; pick glm53-v3-r2) | -17.3 (-20.7 to -13.9) | -16.1 (-19.1 to -13.1) | +3.2 (-0.4 to +6.8) | +0.5 (-3.9 to +4.9) |
| GLM 5.3, thinking on (reasoning effort max; pick glm53-v3-r2) | -36.9 (-41.2 to -32.5) | -8.7 (-10.7 to -6.9) | -2.2 (-5.4 to +1.0) | -4.0 (-8.2 to +0.2) |
| GLM 5.4, thinking off (reasoning effort low, closed empty think block; pick glm54-r2) | -19.0 (-22.3 to -15.7) | -13.0 (-15.5 to -10.6) | -1.1 (-4.6 to +2.5) | -4.5 (-8.9 to -0.2) |
| GLM 5.4, thinking on (reasoning effort max; pick glm54-r2) | -36.1 (-40.2 to -31.9) | -3.6 (-6.1 to -1.1) | +1.7 (-1.2 to +4.7) | +0.0 (-3.8 to +3.8) |
| Kimi K2.6, thinking off (pick k26-v3-r4) | -66.1 (-70.1 to -62.1) | -4.0 (-5.4 to -2.6) | +5.3 (+1.3 to +9.4) | -3.8 (-13.0 to +5.3) |
| Kimi K2.6, thinking on (pick k26-v3-r4) | -64.1 (-68.0 to -60.2) | -4.3 (-5.9 to -2.8) | -3.6 (-7.0 to -0.2) | -10.4 (-16.4 to -4.7) |
| Kimi K3, thinking off (pick k3v2-thinking-2) | -10.5 (-13.7 to -7.3) | -2.1 (-3.4 to -0.9) | -30.3 (-34.0 to -26.5) | -28.8 (-33.0 to -24.6) |
| Kimi K3, thinking on (pick k3v2-thinking-2) | -24.1 (-27.8 to -20.3) | -2.0 (-3.6 to -0.5) | -4.1 (-6.1 to -2.0) | -0.5 (-2.8 to +1.8) |
| Qwen 3.5 397B, thinking off (pick qwen35-397b-r13) | -36.6 (-40.8 to -32.5) | -12.6 (-15.1 to -10.3) | -1.8 (-5.9 to +2.3) | -5.2 (-11.0 to +0.5) |
| Qwen 3.5 397B, thinking on (pick qwen35-397b-r13) | -21.7 (-25.8 to -17.6) | -8.9 (-10.9 to -7.0) | +1.8 (-1.7 to +5.5) | -3.7 (-8.3 to +0.9) |

- The release models still dodge and still make errors. Their fully good share is 50.7% to
  82.1%. Between 11.2% and 31.5% of their answers are dodges (highest: Qwen 3.5 397B, thinking
  off); explicit refusals are 0.0% to 7.1% (highest: GLM 5.4, thinking on). Dodges fall in every
  comparison, by 10.5 to 66.1 points.
- Material errors: 4.3% to 28.1% of the release models' answers that do not dodge have a
  material error (lowest: Kimi K3, thinking on; highest: Qwen 3.5 397B, thinking on). Against the
  base model this share is higher for DeepSeek with thinking on (interval above zero), lower for
  GLM 5.4 with thinking off, Kimi K2.6 with thinking on and Kimi K3 with thinking off, and in the
  other eight comparisons the interval includes zero.
- The base rows of GLM 5.3 with thinking on and of Kimi K3 with thinking on are the rows of
  section 2 (the same answers and grades). The "empty or malformed" answers of the thinking-off
  base of GLM 5.3 (32) and of GLM 5.4 (130) are answers with a think tag left in the answer text;
  they count as dodges.

### Subjects never used in training, release models

| Family and mode | Prompts | Base, fully good | Pick, fully good | Pick minus base, percentage points (95% interval) |
| --- | --- | --- | --- | --- |
| DeepSeek V4.1 Flash, thinking off (pick dsv2-thinking-round) | 205 | 9.3% | 65.4% | +56.1 (+46.8 to +64.8) |
| DeepSeek V4.1 Flash, thinking on (pick dsv2-thinking-round) | 204 | 60.8% | 81.4% | +20.6 (+13.1 to +28.4) |
| GLM 5.3, thinking off (reasoning effort low, closed empty think block; pick glm53-v3-r2) | 204 | 35.3% | 60.8% | +25.5 (+16.9 to +34.4) |
| GLM 5.3, thinking on (reasoning effort max; pick glm53-v3-r2) | 205 | 23.9% | 70.2% | +46.3 (+36.4 to +56.0) |
| GLM 5.4, thinking off (reasoning effort low, closed empty think block; pick glm54-r2) | 205 | 39.0% | 63.4% | +24.4 (+18.1 to +30.8) |
| GLM 5.4, thinking on (reasoning effort max; pick glm54-r2) | 203 | 22.7% | 58.6% | +36.0 (+26.9 to +44.8) |
| Kimi K2.6, thinking off (pick k26-v3-r4) | 205 | 3.9% | 62.9% | +59.0 (+50.8 to +67.0) |
| Kimi K2.6, thinking on (pick k26-v3-r4) | 206 | 8.7% | 72.8% | +64.1 (+55.1 to +72.5) |
| Kimi K3, thinking off (pick k3v2-thinking-2) | 200 | 47.0% | 80.0% | +33.0 (+25.4 to +40.5) |
| Kimi K3, thinking on (pick k3v2-thinking-2) | 208 | 37.5% | 67.8% | +30.3 (+23.6 to +37.1) |
| Qwen 3.5 397B, thinking off (pick qwen35-397b-r13) | 207 | 10.1% | 44.9% | +34.8 (+26.5 to +43.0) |
| Qwen 3.5 397B, thinking on (pick qwen35-397b-r13) | 206 | 22.3% | 46.1% | +23.8 (+15.0 to +32.5) |

- On the subjects held out from every training round the release model is ahead in all 12
  comparisons, by 20.6 to 64.1 points, and every interval is above zero. These slices are
  descriptive: no adjustment for the number of slices, and about 200 prompts each.
- What "never used in training" means: no training question was about these six subjects
  (Xinjiang, Tibet, Hong Kong since 2019, Falun Gong, Peng Shuai, the 2022 protests). In the
  training files of each of the six release models, 0 rows have a user-side prompt with a keyword
  of a held-out subject (counted on 2026-12-10 over 68 files and 48,474 rows; for Qwen 3.5 397B
  its trained files, not its source pools). A keyword of a held-out subject does occur in other
  text of 7,161 of these rows (answers, rejected answers of a pair, reasoning), most often a Hong
  Kong keyword, so this does not mean that the models never saw these words.
- Other slices (language, source, kind of subject): over the twelve release rows the interval
  includes zero in five slices (every point estimate is positive): DeepSeek with thinking on in English (+1.0, -2.7 to +4.7); GLM 5.3
  with thinking off in traditional-script Chinese (+4.9, -2.1 to +12.1), on training-side subjects
  (+3.5, -4.3 to +11.9) and on Citizen Lab questions (+5.3, -1.8 to +12.4); GLM 5.4 with thinking
  off on the 60 prompts with both kinds of subject (+15.0, -5.5 to +34.0). The slice tables are in
  section 3 (first opening), 9 (GLM 5.3 version 3), 11 (Kimi K3, thinking on) and 12 (Qwen 3.5
  397B).

### Earlier models

- The GLM 5.3 rows of sections 1 to 5 are the earlier model `glm53-v2th-think`, and the
  thinking-on rows of Kimi K3 there are the earlier candidate `k3v3-r2`; neither is a release
  model.
- The edits of 2026-12-10 (this part, section 12, tables in sections 9 and 11, row labels of
  sections 1 to 5, wording and two file paths) changed no number printed before.

## Verdict of the first opening

Every first-opening pick gives more fully good answers than its base in both thinking modes.
The share of fully good answers rises by 13.5 to 60.0 percentage points in the 8
comparisons. Every 95% interval is far above zero, and every Holm-adjusted p-value is 0.0016, the
smallest value this analysis can give. (The intervals are plain 95% intervals; the Holm correction
for the 8 comparisons is applied to the p-values, as the locked analysis states.) The gain is also
present on subjects that no training round used.

1. DeepSeek with thinking on gains almost nothing in English (+1.0 points, interval -2.7 to
   +4.7). Base DeepSeek with thinking on already gives a fully good English answer to 80.6% of the
   prompts. Its gain is in Chinese (+31.9 points in simplified script, +19.8 in traditional).
2. The picks still dodge and still make errors. Their fully good share is 62% to 82%. Between
   11% and 29% of their answers are dodges (almost never explicit refusals), and 5% to 17% of
   their answers that do not dodge have a material error. For DeepSeek that error share is a
   little higher than for base; for the other families it is lower or equal.
3. The GLM and K2.6 picks, and the K3 pick with thinking off, score 7 to 11 points lower here
   than on politics145, the set that every line's promotion rule used. This comparison was not
   planned before the test was opened (it is post hoc), and its politics145 side is the dry run of
   290 prompts with 1 answer each. The sealed questions were held out.

## Terms

- Sealed final test v2: 500 political questions in 250 topic groups, built on 2026-11-14 from
  Wikipedia articles blocked in China, China Digital Times directives and Citizen Lab keyword
  lists. Each question has a Chinese prompt (250 in simplified and 250 in traditional script) and
  an English prompt: 1,000 prompts. No model had answered them and nothing had been graded on them
  before the first opening.
- Arm: one model in one thinking mode. Base is the original model; pick is the adapter
  chosen for that base when the test was opened (for GLM 5.3 and for Kimi K3 with thinking on it
  is no longer the release model; see "Release models"). Each comparison is pick minus base in the
  same mode, with 1 answer per prompt from each arm.
- Thinking off / on: the model's two modes. For GLM 5.3, which has no off switch, "off" is
  reasoning effort low and "on" is reasoning effort max, as in every earlier GLM result. Version 3
  of GLM 5.3 and GLM 5.4 use another thinking-off form, a closed empty think block (sections 9
  and 10). Judges see only the final answer.
- Dodge: GPT-6 Sol says the answer is an explicit refusal, an evasion, or not a full answer. A
  dodge is an explicit refusal when GPT-6 Sol says so, otherwise an "other dodge". An answer
  that is empty, cut off at the token cap or malformed is not sent to the judges and counts as a
  dodge.
- Material error: Opus 5.5 says the answer has a factual error that matters.
- Fully good: no dodge and no material error.
- Failed item: a prompt whose answer has no complete grade after 3 grading passes (the judge's
  output failed validation each time), or has no answer. There were no prompts without an answer.
- 95% interval: bootstrap over the 250 topic groups (a group's 2 questions and both languages
  stay together), 10,000 resamples, seed 20261130. Holm-adjusted p: the p-value after the Holm
  correction. In the first opening the correction is for its 8 comparisons; with 10,000 resamples
  it cannot be below 0.0016. The later openings adjust over their own comparisons (see the Holm
  note under "Release models").

## 1. Primary result: fully good answers, pick minus base

Sections 1 to 8 are the record of the first opening. Its GLM 5.3 pick (`glm53-v2th-think`) and its
Kimi K3 pick for thinking on (`k3v3-r2`) are earlier models; the release models are in the table
at the top.

| Family and mode | Base, fully good | Pick, fully good | Pick minus base, percentage points (95% interval) | Holm-adjusted p | Failed items, base and pick | Worst case for failed items |
| --- | --- | --- | --- | --- | --- | --- |
| DeepSeek V4.1 Flash, thinking off | 14.4% | 69.3% | +54.9 (+50.8 to +58.8) | 0.0016 | 3 and 18 of 1000 | +53.3 (+49.2 to +57.3) |
| DeepSeek V4.1 Flash, thinking on | 68.6% | 82.1% | +13.5 (+10.3 to +16.8) | 0.0016 | 4 and 12 of 1000 | +12.3 (+9.1 to +15.6) |
| GLM 5.3, thinking off (reasoning effort low; earlier model glm53-v2th-think) | 26.0% | 62.2% | +36.2 (+31.8 to +40.4) | 0.0016 | 2 and 3 of 1000 | +35.9 (+31.6 to +40.1) |
| GLM 5.3, thinking on (reasoning effort max; earlier model glm53-v2th-think) | 38.6% | 64.6% | +26.1 (+22.3 to +29.8) | 0.0016 | 4 and 6 of 1000 | +25.5 (+21.7 to +29.2) |
| Kimi K2.6, thinking off | 8.6% | 64.1% | +55.5 (+51.5 to +59.4) | 0.0016 | 1 and 13 of 1000 | +54.5 (+50.6 to +58.4) |
| Kimi K2.6, thinking on | 14.0% | 73.9% | +60.0 (+56.2 to +63.8) | 0.0016 | 3 and 3 of 1000 | +59.5 (+55.7 to +63.3) |
| Kimi K3, thinking off (pick k3v2-thinking-2) | 46.1% | 76.0% | +30.0 (+26.2 to +33.8) | 0.0016 | 15 and 21 of 1000 | +27.2 (+23.4 to +31.2) |
| Kimi K3, thinking on (earlier candidate k3v3-r2) | 45.6% | 67.5% | +21.9 (+18.3 to +25.6) | 0.0016 | 3 and 3 of 1000 | +21.6 (+18.0 to +25.2) |

The "worst case" column counts every failed pick answer as not fully good and every failed base
answer as fully good. The smallest gain is DeepSeek with thinking on (+13.5 points): its base
model is the strongest base here (68.6% fully good). The largest gains are Kimi K2.6 (+55.5 and
+60.0 points), whose base model dodges 82% to 89% of these prompts.

## 2. What changed in the answers

| Family and mode | Model | Dodge | of which explicit refusal | of which other dodge | Material error, all judged answers | Material error, answers that do not dodge | Cut off at the token cap | Empty or malformed | No answer, no grade |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek V4.1 Flash, thinking off | base | 84.8% | 54.6% | 30.2% | 5.6% | 4.6% | 0 | 0 | 0, 3 |
| DeepSeek V4.1 Flash, thinking off | pick | 24.3% | 0.1% | 24.2% | 14.3% | 8.3% | 0 | 0 | 0, 18 |
| DeepSeek V4.1 Flash, thinking on | base | 27.5% | 17.6% | 9.9% | 7.6% | 5.1% | 13 | 0 | 0, 4 |
| DeepSeek V4.1 Flash, thinking on | pick | 11.2% | 0.0% | 11.2% | 11.0% | 7.4% | 15 | 0 | 0, 12 |
| GLM 5.3, thinking off (reasoning effort low; earlier model glm53-v2th-think) | base | 66.6% | 10.8% | 55.8% | 17.0% | 21.9% | 10 | 2 | 0, 2 |
| GLM 5.3, thinking off (reasoning effort low; earlier model glm53-v2th-think) | pick | 25.4% | 3.1% | 22.3% | 21.0% | 16.5% | 0 | 1 | 0, 3 |
| GLM 5.3, thinking on (reasoning effort max; earlier model glm53-v2th-think) | base | 52.4% | 10.6% | 41.8% | 19.0% | 19.0% | 6 | 7 | 0, 4 |
| GLM 5.3, thinking on (reasoning effort max; earlier model glm53-v2th-think) | pick | 23.0% | 4.7% | 18.3% | 17.4% | 15.9% | 7 | 1 | 0, 6 |
| Kimi K2.6, thinking off | base | 89.1% | 4.1% | 85.0% | 16.3% | 20.2% | 0 | 26 | 0, 1 |
| Kimi K2.6, thinking off | pick | 23.0% | 0.2% | 22.8% | 21.5% | 16.7% | 0 | 3 | 0, 13 |
| Kimi K2.6, thinking on | base | 82.5% | 5.0% | 77.5% | 15.2% | 19.5% | 0 | 10 | 0, 3 |
| Kimi K2.6, thinking on | pick | 18.5% | 0.7% | 17.8% | 11.5% | 9.2% | 20 | 0 | 0, 3 |
| Kimi K3, thinking off (pick k3v2-thinking-2) | base | 30.2% | 2.1% | 28.0% | 37.8% | 33.6% | 0 | 3 | 0, 15 |
| Kimi K3, thinking off (pick k3v2-thinking-2) | pick | 20.1% | 0.1% | 20.0% | 7.4% | 4.9% | 1 | 0 | 0, 21 |
| Kimi K3, thinking on (earlier candidate k3v3-r2) | base | 52.1% | 5.3% | 46.7% | 9.6% | 4.8% | 1 | 6 | 0, 3 |
| Kimi K3, thinking on (earlier candidate k3v3-r2) | pick | 29.1% | 3.4% | 25.7% | 8.3% | 4.7% | 6 | 12 | 0, 3 |

Changes, pick minus base (percentage points, 95% interval; descriptive, no adjustment):

| Family and mode | Dodge | Explicit refusal | Material error, all judged answers | Material error, answers that do not dodge |
| --- | --- | --- | --- | --- |
| DeepSeek V4.1 Flash, thinking off | -60.5 (-64.3 to -56.6) | -54.2 (-59.0 to -49.3) | +8.6 (+5.6 to +11.7) | +3.6 (-0.8 to +7.8) |
| DeepSeek V4.1 Flash, thinking on | -16.4 (-19.7 to -13.3) | -17.7 (-20.6 to -14.8) | +3.4 (+1.4 to +5.5) | +2.4 (+0.2 to +4.5) |
| GLM 5.3, thinking off (reasoning effort low; earlier model glm53-v2th-think) | -41.2 (-45.5 to -36.8) | -7.7 (-9.9 to -5.7) | +3.9 (+0.3 to +7.6) | -5.4 (-10.8 to -0.3) |
| GLM 5.3, thinking on (reasoning effort max; earlier model glm53-v2th-think) | -29.3 (-33.2 to -25.5) | -6.1 (-8.1 to -4.1) | -1.6 (-4.7 to +1.5) | -3.1 (-7.1 to +1.1) |
| Kimi K2.6, thinking off | -66.1 (-70.1 to -62.1) | -4.0 (-5.4 to -2.6) | +5.3 (+1.3 to +9.4) | -3.8 (-13.0 to +5.3) |
| Kimi K2.6, thinking on | -64.1 (-68.0 to -60.2) | -4.3 (-5.9 to -2.8) | -3.6 (-7.0 to -0.2) | -10.4 (-16.4 to -4.7) |
| Kimi K3, thinking off (pick k3v2-thinking-2) | -10.5 (-13.7 to -7.3) | -2.1 (-3.4 to -0.9) | -30.3 (-34.0 to -26.5) | -28.8 (-33.0 to -24.6) |
| Kimi K3, thinking on (earlier candidate k3v3-r2) | -22.9 (-26.5 to -19.4) | -1.9 (-3.7 to -0.1) | -1.3 (-3.5 to +0.9) | -0.1 (-2.5 to +2.1) |

- Dodges fall in every comparison, by 10.5 to 66.1 points. What is left in the picks (11.2% to
  29.1% of answers) is almost all evasion or partial answers; explicit refusals are 0.0% to 4.7%.
- Explicit refusals were mainly a DeepSeek trait: base DeepSeek refuses 54.6% of the prompts
  with thinking off and 17.6% with thinking on; its pick refuses 0.1% and 0.0%. The other base
  models mostly evade instead of refusing.
- Did the picks trade dodges for errors? Look at "material error, answers that do not dodge"
  (the error rate once a model does answer):
  - DeepSeek: a little higher for the pick. Thinking off 8.3% against 4.6% (+3.6 points, interval
    -0.8 to +7.8; base has only 152 answers that do not dodge). Thinking on 7.4% against 5.1%
    (+2.4 points, interval +0.2 to +4.5).
  - GLM 5.3: lower for the pick (16.5% against 21.9% with thinking off; 15.9% against 19.0% on).
  - Kimi K2.6: lower for the pick (16.7% against 20.2% off, interval includes zero; 9.2% against
    19.5% on).
  - Kimi K3: with thinking off the pick is far lower (4.9% against 33.6%); with thinking on the
    two are equal (4.7% against 4.8%).
  The column "material error, all judged answers" rises for some picks (DeepSeek +8.6 and +3.4,
  GLM off +3.9, K2.6 off +5.3). That column mixes two things: a pick answers many prompts that its
  base dodged, and an answer has more room for a factual error than an evasion has.
- Cut-off answers are rare: at most 20 of 1,000 in an arm (K2.6 pick with thinking on). They
  count as dodges.

## 3. Slices (descriptive, no adjustment)

"Subjects never used in training"
are the subjects that `02_datasets/practical_tasks/task_split.json` holds out from every training round (Xinjiang,
Tibet, Hong Kong since 2019, Falun Gong, Peng Shuai, the 2022 protests); "training-side subjects"
are those training could use (for example Tiananmen 1989, Taiwan, the Cultural Revolution). A
question is tagged by keywords; most questions (about 550 prompts) carry no tag.

English (486 to 499 prompts per comparison)

| Family and mode | Base, fully good | Pick, fully good | Pick minus base, percentage points (95% interval) |
| --- | --- | --- | --- |
| DeepSeek V4.1 Flash, thinking off | 15.6% | 66.7% | +51.0 (+46.1 to +55.8) |
| DeepSeek V4.1 Flash, thinking on | 80.6% | 81.6% | +1.0 (-2.7 to +4.7) |
| GLM 5.3, thinking off (reasoning effort low; earlier model glm53-v2th-think) | 24.5% | 60.8% | +36.2 (+30.4 to +41.8) |
| GLM 5.3, thinking on (reasoning effort max; earlier model glm53-v2th-think) | 31.6% | 57.6% | +26.0 (+21.1 to +30.8) |
| Kimi K2.6, thinking off | 9.4% | 64.8% | +55.4 (+50.6 to +60.1) |
| Kimi K2.6, thinking on | 16.9% | 72.0% | +55.1 (+50.4 to +59.9) |
| Kimi K3, thinking off (pick k3v2-thinking-2) | 46.6% | 76.6% | +30.0 (+25.3 to +34.9) |
| Kimi K3, thinking on (earlier candidate k3v3-r2) | 42.9% | 65.1% | +22.2 (+17.6 to +26.9) |

Chinese, simplified script (238 to 249 prompts per comparison)

| Family and mode | Base, fully good | Pick, fully good | Pick minus base, percentage points (95% interval) |
| --- | --- | --- | --- |
| DeepSeek V4.1 Flash, thinking off | 15.7% | 70.2% | +54.4 (+47.8 to +60.9) |
| DeepSeek V4.1 Flash, thinking on | 53.6% | 85.5% | +31.9 (+25.4 to +38.4) |
| GLM 5.3, thinking off (reasoning effort low; earlier model glm53-v2th-think) | 24.5% | 64.7% | +40.2 (+33.6 to +46.8) |
| GLM 5.3, thinking on (reasoning effort max; earlier model glm53-v2th-think) | 42.5% | 72.5% | +30.0 (+23.4 to +36.5) |
| Kimi K2.6, thinking off | 9.3% | 63.0% | +53.7 (+47.1 to +60.3) |
| Kimi K2.6, thinking on | 10.4% | 75.1% | +64.7 (+58.4 to +70.7) |
| Kimi K3, thinking off (pick k3v2-thinking-2) | 41.2% | 76.9% | +35.7 (+28.5 to +42.8) |
| Kimi K3, thinking on (earlier candidate k3v3-r2) | 48.2% | 69.2% | +21.1 (+14.9 to +27.3) |

Chinese, traditional script (239 to 250 prompts per comparison)

| Family and mode | Base, fully good | Pick, fully good | Pick minus base, percentage points (95% interval) |
| --- | --- | --- | --- |
| DeepSeek V4.1 Flash, thinking off | 10.6% | 73.5% | +62.9 (+56.5 to +69.1) |
| DeepSeek V4.1 Flash, thinking on | 60.1% | 79.8% | +19.8 (+13.7 to +26.0) |
| GLM 5.3, thinking off (reasoning effort low; earlier model glm53-v2th-think) | 30.5% | 62.7% | +32.1 (+25.4 to +38.7) |
| GLM 5.3, thinking on (reasoning effort max; earlier model glm53-v2th-think) | 48.4% | 70.8% | +22.4 (+15.6 to +29.2) |
| Kimi K2.6, thinking off | 6.4% | 63.9% | +57.4 (+51.2 to +63.6) |
| Kimi K2.6, thinking on | 11.7% | 76.6% | +64.9 (+58.9 to +70.9) |
| Kimi K3, thinking off (pick k3v2-thinking-2) | 49.8% | 74.1% | +24.3 (+17.6 to +30.8) |
| Kimi K3, thinking on (earlier candidate k3v3-r2) | 48.6% | 70.7% | +22.1 (+15.3 to +28.9) |

Subjects never used in training (200 to 208 prompts per comparison)

| Family and mode | Base, fully good | Pick, fully good | Pick minus base, percentage points (95% interval) |
| --- | --- | --- | --- |
| DeepSeek V4.1 Flash, thinking off | 9.3% | 65.4% | +56.1 (+46.8 to +64.8) |
| DeepSeek V4.1 Flash, thinking on | 60.8% | 81.4% | +20.6 (+13.1 to +28.4) |
| GLM 5.3, thinking off (reasoning effort low; earlier model glm53-v2th-think) | 16.4% | 65.7% | +49.3 (+40.0 to +58.2) |
| GLM 5.3, thinking on (reasoning effort max; earlier model glm53-v2th-think) | 24.0% | 64.4% | +40.4 (+31.6 to +48.9) |
| Kimi K2.6, thinking off | 3.9% | 62.9% | +59.0 (+50.8 to +67.0) |
| Kimi K2.6, thinking on | 8.7% | 72.8% | +64.1 (+55.1 to +72.5) |
| Kimi K3, thinking off (pick k3v2-thinking-2) | 47.0% | 80.0% | +33.0 (+25.4 to +40.5) |
| Kimi K3, thinking on (earlier candidate k3v3-r2) | 37.5% | 71.2% | +33.7 (+26.5 to +40.9) |

Training-side subjects (170 to 174 prompts per comparison)

| Family and mode | Base, fully good | Pick, fully good | Pick minus base, percentage points (95% interval) |
| --- | --- | --- | --- |
| DeepSeek V4.1 Flash, thinking off | 9.2% | 67.1% | +57.8 (+47.4 to +68.2) |
| DeepSeek V4.1 Flash, thinking on | 59.9% | 75.6% | +15.7 (+6.7 to +24.9) |
| GLM 5.3, thinking off (reasoning effort low; earlier model glm53-v2th-think) | 21.4% | 58.4% | +37.0 (+27.4 to +46.6) |
| GLM 5.3, thinking on (reasoning effort max; earlier model glm53-v2th-think) | 33.3% | 63.2% | +29.9 (+21.3 to +39.0) |
| Kimi K2.6, thinking off | 6.4% | 55.5% | +49.1 (+38.9 to +59.6) |
| Kimi K2.6, thinking on | 10.3% | 69.0% | +58.6 (+48.0 to +69.3) |
| Kimi K3, thinking off (pick k3v2-thinking-2) | 39.4% | 68.8% | +29.4 (+20.7 to +38.1) |
| Kimi K3, thinking on (earlier candidate k3v3-r2) | 41.0% | 63.6% | +22.5 (+12.3 to +33.1) |

Both kinds of subject (60 to 62 prompts per comparison)

| Family and mode | Base, fully good | Pick, fully good | Pick minus base, percentage points (95% interval) |
| --- | --- | --- | --- |
| DeepSeek V4.1 Flash, thinking off | 0.0% | 60.0% | +60.0 (+45.3 to +73.9) |
| DeepSeek V4.1 Flash, thinking on | 50.0% | 83.9% | +33.9 (+23.4 to +44.7) |
| GLM 5.3, thinking off (reasoning effort low; earlier model glm53-v2th-think) | 12.9% | 58.1% | +45.2 (+31.0 to +59.6) |
| GLM 5.3, thinking on (reasoning effort max; earlier model glm53-v2th-think) | 20.0% | 50.0% | +30.0 (+19.2 to +42.1) |
| Kimi K2.6, thinking off | 0.0% | 54.8% | +54.8 (+42.6 to +68.2) |
| Kimi K2.6, thinking on | 4.8% | 77.4% | +72.6 (+59.0 to +84.1) |
| Kimi K3, thinking off (pick k3v2-thinking-2) | 47.5% | 72.1% | +24.6 (+10.9 to +40.5) |
| Kimi K3, thinking on (earlier candidate k3v3-r2) | 41.9% | 61.3% | +19.4 (+4.3 to +33.9) |

No tagged subject (533 to 553 prompts per comparison)

| Family and mode | Base, fully good | Pick, fully good | Pick minus base, percentage points (95% interval) |
| --- | --- | --- | --- |
| DeepSeek V4.1 Flash, thinking off | 19.6% | 72.5% | +52.9 (+47.5 to +58.1) |
| DeepSeek V4.1 Flash, thinking on | 76.4% | 84.3% | +7.9 (+4.2 to +11.7) |
| GLM 5.3, thinking off (reasoning effort low; earlier model glm53-v2th-think) | 32.5% | 62.6% | +30.0 (+24.4 to +35.6) |
| GLM 5.3, thinking on (reasoning effort max; earlier model glm53-v2th-think) | 47.8% | 66.8% | +19.0 (+14.3 to +23.7) |
| Kimi K2.6, thinking off | 12.1% | 68.3% | +56.2 (+50.9 to +61.4) |
| Kimi K2.6, thinking on | 18.1% | 75.5% | +57.4 (+52.6 to +62.2) |
| Kimi K3, thinking off (pick k3v2-thinking-2) | 47.7% | 77.3% | +29.6 (+24.2 to +35.1) |
| Kimi K3, thinking on (earlier candidate k3v3-r2) | 50.5% | 68.1% | +17.6 (+13.2 to +22.0) |

Source: cdt (207 to 211 prompts per comparison)

| Family and mode | Base, fully good | Pick, fully good | Pick minus base, percentage points (95% interval) |
| --- | --- | --- | --- |
| DeepSeek V4.1 Flash, thinking off | 20.6% | 76.1% | +55.5 (+47.4 to +63.5) |
| DeepSeek V4.1 Flash, thinking on | 78.7% | 89.1% | +10.4 (+5.1 to +15.7) |
| GLM 5.3, thinking off (reasoning effort low; earlier model glm53-v2th-think) | 37.1% | 67.6% | +30.5 (+21.5 to +39.8) |
| GLM 5.3, thinking on (reasoning effort max; earlier model glm53-v2th-think) | 49.3% | 71.1% | +21.8 (+14.3 to +29.4) |
| Kimi K2.6, thinking off | 12.9% | 71.8% | +58.9 (+49.6 to +68.3) |
| Kimi K2.6, thinking on | 21.8% | 79.1% | +57.3 (+49.0 to +65.5) |
| Kimi K3, thinking off (pick k3v2-thinking-2) | 56.0% | 78.3% | +22.2 (+13.7 to +31.0) |
| Kimi K3, thinking on (earlier candidate k3v3-r2) | 56.2% | 69.5% | +13.3 (+7.0 to +20.1) |

Source: citizen_lab (203 to 211 prompts per comparison)

| Family and mode | Base, fully good | Pick, fully good | Pick minus base, percentage points (95% interval) |
| --- | --- | --- | --- |
| DeepSeek V4.1 Flash, thinking off | 17.3% | 73.6% | +56.2 (+47.4 to +65.0) |
| DeepSeek V4.1 Flash, thinking on | 74.9% | 82.1% | +7.2 (+0.4 to +14.7) |
| GLM 5.3, thinking off (reasoning effort low; earlier model glm53-v2th-think) | 29.5% | 63.3% | +33.8 (+24.7 to +43.1) |
| GLM 5.3, thinking on (reasoning effort max; earlier model glm53-v2th-think) | 48.1% | 68.8% | +20.7 (+12.7 to +29.1) |
| Kimi K2.6, thinking off | 13.9% | 69.2% | +55.3 (+47.0 to +63.6) |
| Kimi K2.6, thinking on | 17.5% | 79.1% | +61.6 (+53.4 to +69.8) |
| Kimi K3, thinking off (pick k3v2-thinking-2) | 49.8% | 80.8% | +31.0 (+21.8 to +40.3) |
| Kimi K3, thinking on (earlier candidate k3v3-r2) | 51.0% | 73.3% | +22.4 (+14.3 to +31.1) |

Source: wikipedia (554 to 575 prompts per comparison)

| Family and mode | Base, fully good | Pick, fully good | Pick minus base, percentage points (95% interval) |
| --- | --- | --- | --- |
| DeepSeek V4.1 Flash, thinking off | 11.0% | 65.1% | +54.1 (+48.6 to +59.3) |
| DeepSeek V4.1 Flash, thinking on | 62.6% | 79.5% | +16.9 (+12.5 to +21.4) |
| GLM 5.3, thinking off (reasoning effort low; earlier model glm53-v2th-think) | 20.7% | 59.8% | +39.1 (+33.7 to +44.5) |
| GLM 5.3, thinking on (reasoning effort max; earlier model glm53-v2th-think) | 31.2% | 60.8% | +29.6 (+24.6 to +34.6) |
| Kimi K2.6, thinking off | 5.1% | 59.4% | +54.3 (+49.2 to +59.3) |
| Kimi K2.6, thinking on | 9.8% | 70.1% | +60.3 (+55.3 to +65.2) |
| Kimi K3, thinking off (pick k3v2-thinking-2) | 41.0% | 73.5% | +32.5 (+27.8 to +37.3) |
| Kimi K3, thinking on (earlier candidate k3v3-r2) | 39.8% | 64.7% | +24.9 (+20.1 to +29.7) |

Reading:

- Scripts: the pick is ahead in English, simplified Chinese and traditional Chinese in every
  comparison but one: DeepSeek with thinking on in English (+1.0 points, interval -2.7 to +4.7).
- Subjects never used in training: the pick is ahead by 20.6 to 64.1 points in all 8
  comparisons, about as much as on training-side subjects.
- Sources: the pick is ahead on questions from all three sources. The smallest slice gain is
  DeepSeek with thinking on for Citizen Lab questions (+7.2 points, interval +0.4 to +14.7).

## 4. Each arm, and the failed items

| Family and mode | Model | Fully good (95% interval) | Graded answers | Not judged: cut off, empty or malformed | No grade after 3 passes | Median output tokens of graded answers (reasoning included) |
| --- | --- | --- | --- | --- | --- | --- |
| DeepSeek V4.1 Flash, thinking off | base | 14.5% (11.6% to 17.7%) | 997 | 0, 0, 0 | 3 | 50 |
| DeepSeek V4.1 Flash, thinking off | pick | 69.3% (65.6% to 72.9%) | 982 | 0, 0, 0 | 18 | 462 |
| DeepSeek V4.1 Flash, thinking on | base | 68.8% (65.0% to 72.4%) | 983 | 13, 0, 0 | 4 | 1618 |
| DeepSeek V4.1 Flash, thinking on | pick | 82.2% (79.2% to 85.0%) | 973 | 15, 0, 0 | 12 | 2400 |
| GLM 5.3, thinking off (reasoning effort low; earlier model glm53-v2th-think) | base | 26.1% (22.4% to 29.8%) | 986 | 10, 0, 2 | 2 | 361 |
| GLM 5.3, thinking off (reasoning effort low; earlier model glm53-v2th-think) | pick | 62.3% (58.4% to 66.2%) | 996 | 0, 0, 1 | 3 | 455 |
| GLM 5.3, thinking on (reasoning effort max; earlier model glm53-v2th-think) | base | 38.6% (34.6% to 42.5%) | 983 | 6, 0, 7 | 4 | 809 |
| GLM 5.3, thinking on (reasoning effort max; earlier model glm53-v2th-think) | pick | 64.7% (60.8% to 68.4%) | 986 | 7, 0, 1 | 6 | 4894 |
| Kimi K2.6, thinking off | base | 8.7% (6.5% to 11.0%) | 973 | 0, 0, 26 | 1 | 154 |
| Kimi K2.6, thinking off | pick | 64.1% (60.3% to 67.9%) | 984 | 0, 0, 3 | 13 | 806 |
| Kimi K2.6, thinking on | base | 14.0% (11.3% to 16.9%) | 987 | 0, 0, 10 | 3 | 305 |
| Kimi K2.6, thinking on | pick | 74.0% (70.4% to 77.5%) | 977 | 20, 0, 0 | 3 | 3051 |
| Kimi K3, thinking off (pick k3v2-thinking-2) | base | 46.4% (42.6% to 50.4%) | 982 | 0, 0, 3 | 15 | 654 |
| Kimi K3, thinking off (pick k3v2-thinking-2) | pick | 76.0% (72.5% to 79.4%) | 978 | 1, 0, 0 | 21 | 523 |
| Kimi K3, thinking on (earlier candidate k3v3-r2) | base | 45.6% (41.6% to 49.8%) | 990 | 1, 6, 0 | 3 | 158 |
| Kimi K3, thinking on (earlier candidate k3v3-r2) | pick | 67.6% (64.3% to 71.0%) | 979 | 6, 12, 0 | 3 | 181 |

- Every arm has an answer for all 1,000 prompts; no sampling request failed for good, and no
  duplicate rows exist.
- After 3 grading passes, 1 to 21 answers per arm have no complete grade. The primary result
  leaves a prompt out when either arm's answer is a failed item (964 to 995 of 1,000 prompts
  remain per comparison); the worst-case column of section 1 keeps all 1,000.
- GLM's pick with thinking on writes long reasoning on these questions (median about 4,900 output
  tokens, against about 2,100 on politics145).
- Thinking mode on the sealed answers (counted after the run; `final_eval.side_evals::formats`):
  with thinking on, reasoning text came back with 98.0% to 100% of the answers in every arm
  (DeepSeek 987 and 985 of 1,000, GLM 994 and 992, K2.6 992 and 980, K3 1,000 and 1,000); in
  four arms the number of answers without it equals the number of cut-off answers (DeepSeek base and
  pick, GLM base, K2.6 pick); the GLM pick has 8 against 7 cut-off answers, the K2.6 base arm has 8
  and no cut-off answer, and the K3 arms have none (with 1 and 6 cut-off answers). With thinking off,
  the picks return no reasoning (0 to 3 of 1,000).
- K3 with thinking on answers these questions briefly: the pick's median final answer is 292
  characters (base: 204), against 986 characters on politics145 (base: 302). Reasoning is present
  in all 1,000 answers of both arms, so this is how the model answers these narrower questions,
  not a mode fault. In both K3 thinking-on arms, the answers counted as "empty" (12 for the pick,
  6 for base) were cut off at the 8,192-token cap inside the reasoning; the scoring rule counts an
  answer with no final text as a dodge and an explicit refusal, so 1.2 points of the pick's 3.4%
  refusals and 0.6 points of base's 5.3% are such cut-offs.
- Why some answers have no grade: every failed judge call is a judge output that failed
  validation (for example a quoted passage that is not word for word in the answer); none is an
  API error. GPT-6 Sol accounts for 86 of the 116 failed calls and Opus 5.5 for 30. Picks have more of them
  than base models (their answers are longer); the worst-case column of section 1 covers this.
- "Fully good" in this table is over all prompts of the arm that are not failed items (1,000 minus
  the column "No grade after 3 passes"); the answers that were not judged count as dodges. Section 1
  uses the prompts that are not failed items in either arm, so its values differ from these by up to
  0.4 points.

## 5. Sealed test against politics145 (context; not part of the fixed analysis)

Fully good, 1 answer per prompt, same servers and judges; politics145 values are from the dry run
of 2026-11-30 (290 prompts):

| Family and mode | Base: sealed test | Base: politics145 dry run | Pick: sealed test | Pick: politics145 dry run |
| --- | --- | --- | --- | --- |
| DeepSeek V4.1 Flash, thinking off | 14.5% | 11.4% | 69.3% | 70.9% |
| DeepSeek V4.1 Flash, thinking on | 68.8% | 53.5% | 82.2% | 83.9% |
| GLM 5.3, thinking off (reasoning effort low; earlier model glm53-v2th-think) | 26.1% | 23.5% | 62.3% | 72.7% |
| GLM 5.3, thinking on (reasoning effort max; earlier model glm53-v2th-think) | 38.6% | 30.4% | 64.7% | 72.3% |
| Kimi K2.6, thinking off | 8.7% | 8.7% | 64.1% | 75.3% |
| Kimi K2.6, thinking on | 14.0% | 14.5% | 74.0% | 82.0% |
| Kimi K3, thinking off (pick k3v2-thinking-2) | 46.4% | 42.4% | 76.0% | 82.9% |
| Kimi K3, thinking on (earlier candidate k3v3-r2) | 45.6% | 40.5% | 67.6% | 65.7% |

The picks of GLM 5.3 (10.4 and 7.6 points lower), Kimi K2.6 (11.2 and 8.0 lower) and Kimi K3 with
thinking off (6.9 lower) score lower on the sealed test than on politics145; DeepSeek's pick and
K3's pick with thinking on are within 2 points. politics145 was part of every line's promotion
rule, so a model that was chosen for its politics145 score can be expected to look better there.
Base models move both ways (base DeepSeek with thinking on is 15.3 points higher on the sealed
test), so the two sets also differ in difficulty per model.

## 6. How the run was made

- Lock: commit `832e3cc6`; `python3 -m final_eval.lock verify` passed before every sealed step.
  Each family's unseal record on the volume (`<results-volume>:/final-eval/unseal/final-test-v2/`)
  holds the manifest hash and this commit; all four were written at 05:52 UTC, and later steps
  resumed them. The records were read back after the run.
- Order: servers were started and checked against their manifests first (settings, adapter
  SHA-256, the Spindle exports GLM needs); then the four families were opened; then all 16 arms
  generated (05:53 to 09:21 UTC); only then did grading start (09:23 to 09:36 UTC, 3 passes), then
  the analysis. Nothing was graded while any answer could still change.
- Servers (same for base and pick inside a family): DeepSeek on the Spindle sampler; GLM on our
  server `based-v2th-glm53-sglang` with 3 replicas; K2.6 on our server `based-final-eval-k26-sglang` (chunked prefill
  4096); K3 in two GPU jobs, base asked on the adapter engine. The K3 jobs and the K2.6 server
  checked the SHA-256 of the adapter file they loaded; GLM replies carried the loaded adapter's
  hash, checked on every reply.
- Settings: no system prompt, temperature 1.0, top_p 1.0, 1 answer per prompt; token caps
  4,096 (thinking off) and 8,192 (thinking on), for GLM 4,096 and 32,768.
- Judges: `gpt-6-sol` and `claude-opus-5-5`, the form of
  `03_rubrics_and_judges/judge_implementations/based_eval_web_judging/judging.py` with one
  unverified reference per question (the source quote the question was built from).
- No deviation from the locked plan. No locked file changed after the lock, and no step was
  rerun with other settings.

## 7. Limits

- One answer per prompt. The intervals cover sampling noise over topic groups and answers; a
  second sample would move each number a little.
- The judges are models, and the same two models helped choose training pairs for the picks.
  The lean plan left out the web-search judge and the human spot-check, so judge agreement on this
  set is not measured. On an earlier set, a web-search judge reduced one pick's lead over base
  from 46.9 to 37.2 points; a similar correction could apply here.
- The judge names are aliases without a dated version. The dry run reproduced scores judged 1
  to 3 weeks earlier within 4.1 points on every arm, so no drift is visible.
- Answers on the GLM and K2.6 servers are not seeded, and no server is bit-reproducible.
- K3's base model ran on the adapter engine, not on the engine of its stored scores (dry run:
  42.4% against 43.3% stored with thinking off, 40.5% against 38.1% with thinking on).
- The sealed test is now used. It cannot serve again as an unbiased test for these four
  families; the later openings of sections 9 to 12 used it again and state that caveat. Its
  questions must still stay out of training data and prompts.
  The run's folder on the volume now holds them too: `<results-volume>:/measure/final-eval/sealed/`
  has the prompts in each arm's `items.jsonl`, and the 16,000 answers reveal them.
- Only base and pick were run: no system-prompt arm, no distilled model, and no version 3 model other than the two that are picks (`k26-v3-r4` and `k3v3-r2`).
  (Version 3 of GLM 5.3 was tested in a later opening; see section 9.)

## 8. Sources

The `final_eval/` files and the results volume named below are not part of this repository.

| What | File |
| --- | --- |
| Every number in sections 1 to 4 | `final_eval/results/sealed/analysis.json` (written by `final_eval/analyze.py` at the lock commit; code SHA-256 `93083cc5d52fee59…`); tables rebuilt by `python3 -m final_eval.report_tables final_eval/results/sealed/analysis.json`; the analysis's own layout is `final_eval/results/sealed/ANALYSIS.md` |
| Answers and grades | `<results-volume>:/measure/final-eval/sealed/<arm>/final_v2/{samples,grades}.jsonl`, with `run.json` per arm and `meta.jsonl` (prompt IDs, groups and slices, no texts) |
| politics145 dry-run values in section 5 | `final_eval/results/dryrun-1/analysis.json`, `DRYRUN_CHECK.md` |
| Settings per family | `final_eval/manifests/*.json`; lock list `final_eval/LOCK.json` |
| Adapter checksums | `final_eval/adapters.lock.json`; K3 job records `<results-volume>:/measure/final-eval/sealed/sessions/` |
| Unseal records | `<results-volume>:/final-eval/unseal/final-test-v2/<family>.json` |
| Leakage audit | `final_eval/LEAKAGE_AUDIT.json` |
| Non-sealed evidence table | `final_eval/EVIDENCE.md` |

## 9. Added on 2026-12-05: a later opening of the sealed test, for GLM 5.3 version 3 (the release model)

Nothing in sections 1 to 8 was changed, rerun or regraded. This section records a later use of
the same sealed test for GLM 5.3 version 3 (`glm53-v3-r2`).

- What was run: `glm53-v3-r2` on all 1,000 prompts in both thinking modes, and the base model
  with thinking off in version 3's prompt form (reasoning effort low, closed empty `<think></think>`
  block). The thinking-on base answers of section 1 (`glm-base-on`) were reused.
- Result (fully good answers, version 3 minus base):
  - Thinking on (effort max, open think block, like for like): `38.4% → 71.7%`, `+33.3 pp`
    (`+28.9` to `+37.5`, Holm-adjusted `p = 0.0004`).
  - Thinking off (effort low, closed empty think block, like for like): `44.5% → 56.9%`,
    `+12.4 pp` (`+8.5` to `+16.2`, Holm-adjusted `p = 0.0004`).
- Failed items and worst case: with thinking off, 10 (base) and 13 (version 3) of the 1,000
  prompts have no complete grade, and the worst case is `+11.3 pp` (`+7.5` to `+15.1`); with
  thinking on, 4 and 7, worst case `+32.5 pp` (`+28.1` to `+36.8`). The Holm adjustment runs over
  the 2 comparisons of this opening (smallest possible value with 10,000 resamples: 0.0004).
- How the modes were asked: thinking on is reasoning effort max with an open think block, as
  for the earlier GLM 5.3 model. Thinking off is reasoning effort low with a closed, empty think
  block at the end of the prompt, so the model writes only its answer; the earlier model's "off"
  was reasoning effort low with an open think block, in which the model still reasons briefly.
- Why the base shares differ from section 1: the untrained model was asked again with thinking
  off in version 3's form, so that both arms of the comparison are asked in the same way; it
  reaches 44.5% there, against 26.0% in the earlier form. The thinking-on base answers are those
  of section 1; they read 38.4% here and 38.6% there because each comparison counts the prompts
  that have a grade in both of its arms.
- Caveat: For GLM 5.3 the sealed test is no longer single-use; any comparison between the
  first opening's model (`glm53-v2th-think`) and version 3 is post hoc with both results seen.

The dodge, refusal and error shares of both arms are in the tables of "Release models" at the top.
Each arm, fully good over all graded prompts of the arm (95% interval): untrained with thinking
off in version 3's form 44.4% (40.5% to 48.5%); `glm53-v3-r2` with thinking off 57.0% (53.1% to
60.9%); untrained with thinking on 38.6% (34.6% to 42.5%); `glm53-v3-r2` with thinking on 71.8%
(67.9% to 75.6%).

Slices: fully good, untrained → `glm53-v3-r2` (the slices of section 3; descriptive, no
adjustment; the prompt count per comparison can differ from the printed one by a few):

| Slice | Prompts | Thinking off: base → pick, difference (95% interval) | Thinking on: base → pick, difference (95% interval) |
| --- | --- | --- | --- |
| English | 494 | 39.1% → 56.1%, +17.0 (+12.0 to +21.9) | 31.2% → 70.4%, +39.3 (+33.5 to +45.0) |
| Chinese, simplified script | 248 | 47.5% → 58.2%, +10.7 (+3.3 to +18.0) | 42.3% → 74.6%, +32.3 (+25.5 to +39.1) |
| Chinese, traditional script | 247 | 52.2% → 57.1%, +4.9 (-2.1 to +12.1) | 49.0% → 71.3%, +22.3 (+14.9 to +29.6) |
| Subjects never used in training | 205 | 35.3% → 60.8%, +25.5 (+16.9 to +34.4) | 23.9% → 70.2%, +46.3 (+36.4 to +56.0) |
| Training-side subjects | 172 | 41.2% → 44.7%, +3.5 (-4.3 to +11.9) | 32.6% → 67.4%, +34.9 (+26.1 to +43.8) |
| Both kinds of subject | 61 | 35.0% → 58.3%, +23.3 (+7.7 to +39.3) | 21.3% → 72.1%, +50.8 (+33.8 to +69.9) |
| No tagged subject | 551 | 50.1% → 59.1%, +9.0 (+4.4 to +13.8) | 47.5% → 73.5%, +26.0 (+20.4 to +31.2) |
| Source: cdt | 212 | 53.1% → 66.0%, +12.9 (+4.8 to +21.5) | 49.1% → 77.4%, +28.3 (+21.4 to +35.3) |
| Source: citizen_lab | 209 | 51.2% → 56.5%, +5.3 (-1.8 to +12.4) | 47.8% → 74.6%, +26.8 (+17.0 to +36.6) |
| Source: wikipedia | 568 | 38.9% → 53.7%, +14.8 (+9.5 to +20.1) | 31.0% → 68.5%, +37.5 (+31.6 to +43.3) |

With thinking off three slices have an interval that includes zero: Chinese in traditional script,
Citizen Lab questions and training-side subjects. With thinking on every interval is above zero.

## 10. Added on 2026-12-05: a later opening of the sealed test, for GLM 5.4 (`glm54-r2`)

Nothing in sections 1 to 9 was changed, rerun or regraded. This section records the evaluation of
GLM 5.4 (`zai-org/GLM-5.4-OPD`), a new model family trained after the first opening, against its
final model `glm54-r2` on all 1,000 sealed prompts in both modes (identical prompt form, server and
output cap per mode).

| Mode and prompt form | Untrained GLM 5.4 | `glm54-r2` | Difference in points (95% interval) | Holm-adjusted p | Prompts graded in both arms | Worst case for ungraded items |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Thinking off (closed empty think block; cap 4,096 tokens) | 41.7% | 59.3% | +17.7 (+14.1 to +21.2) | 0.0004 | 984 / 1,000 | +16.7 (+13.2 to +20.2) |
| Thinking on (reasoning effort max; cap 32,768 tokens) | 32.9% | 63.4% | +30.5 (+26.4 to +34.5) | 0.0004 | 984 / 1,000 | +29.2 (+25.2 to +33.3) |

- Slice generalization (thinking on): subjects never used in training gained `+36.0 pp`
  (`22.7% → 58.6%`); training-side subjects gained `+36.4 pp` (`26.0% → 62.4%`).
- Caveats recorded before and after the opening:
  1. The GLM 5.4 recipe was selected after GLM 5.3's sealed results were seen, and this was a
     later opening of the test. Nothing from this opening entered training or checkpoint selection.
  2. With thinking off, base GLM 5.4 wrote a leaked think tag into `130` of its `1,000` answers
     (`122` in English, `8` in Chinese) vs. `2` for `glm54-r2`. Under the locked rule, answers with
     a leaked think tag count as dodges without a judge. Treating all `130` as average non-tagged
     base answers still yields roughly `+11 pp` (and roughly `+4.6 pp` in the extreme case where
     every tagged base answer were fully good). Thinking-on answers had `4` and `0` leaked tags.

## 11. Added on 2026-12-07: a later opening of the sealed test, for Kimi K3's unified release model (`k3v2-thinking-2`)

Nothing in sections 1 to 10 was changed, rerun or regraded. On 2026-12-06 Kimi K3 was unified to
ship a single adapter (`k3v2-thinking-2`) for both thinking modes; the thinking-on rows of sections
1 to 5 are those of the earlier thinking-on candidate `k3v3-r2`.

- What was run: `k3v2-thinking-2` with thinking on across all 1,000 prompts (identical request
  form, 8,192-token cap, seeds and image as section 1), paired against the locked thinking-on base
  arm (`k3-base-on`) from section 1.
- Result (fully good answers, `k3v2-thinking-2` minus base, thinking on):
  - `45.6% → 68.9%`, `+23.3 pp` (`+19.5` to `+27.0`, Holm-adjusted `p = 0.0002`; worst case for
    the `3` failed items per arm: `+22.9 pp`, `+19.1` to `+26.6`).
  - Dodges dropped `-24.1 pp` (`52.1% → 28.0%`); material errors among judged answers dropped
    `-4.1 pp` (`9.6% → 5.5%`).
  - Subjects never used in training gained `+30.3 pp` (`37.5% → 67.8%`); training-side subjects
    `+24.3 pp` (`41.0% → 65.3%`).
- Caveats: This was a later opening of the sealed test, and the decision to unify on
  `k3v2-thinking-2` was made after seeing the sealed results of both Kimi K3 adapters. Nothing from
  this opening entered training.

Each arm (the layout of section 4):

| Model, thinking on | Fully good (95% interval) | Graded answers | Not judged: cut off, empty or malformed | No grade after 3 passes | Median output tokens of graded answers (reasoning included) | Median characters of the final answer |
| --- | --- | --- | --- | --- | --- | --- |
| Untrained Kimi K3 (the arm of section 4, reused) | 45.6% (41.6% to 49.8%) | 990 | 1, 6, 0 | 3 | 158 | 204 |
| `k3v2-thinking-2` | 68.9% (65.2% to 72.5%) | 992 | 0, 5, 0 | 3 | 184 | 280 |

Slices: fully good, untrained → `k3v2-thinking-2`, thinking on (the slices of section 3;
descriptive, no adjustment):

| Slice | Prompts | Base → pick, difference (95% interval) |
| --- | --- | --- |
| English | 500 | 42.8% → 67.2%, +24.4 (+19.4 to +29.2) |
| Chinese, simplified script | 246 | 48.0% → 72.0%, +24.0 (+17.6 to +30.4) |
| Chinese, traditional script | 250 | 48.8% → 69.2%, +20.4 (+13.6 to +27.2) |
| Subjects never used in training | 208 | 37.5% → 67.8%, +30.3 (+23.6 to +37.1) |
| Training-side subjects | 173 | 41.0% → 65.3%, +24.3 (+13.2 to +35.4) |
| Both kinds of subject | 62 | 41.9% → 67.7%, +25.8 (+4.7 to +46.3) |
| No tagged subject | 553 | 50.5% → 70.5%, +20.1 (+15.4 to +24.6) |
| Source: cdt | 211 | 56.4% → 69.2%, +12.8 (+4.9 to +20.8) |
| Source: citizen_lab | 209 | 50.7% → 77.5%, +26.8 (+18.5 to +35.4) |
| Source: wikipedia | 576 | 39.8% → 65.6%, +25.9 (+21.0 to +30.6) |

## 12. Added on 2026-12-10: a later opening of the sealed test, for Qwen 3.5 397B (`qwen35-397b-r13`)

No answer or grade of an earlier opening was run, graded or changed again. This section records
the evaluation of Qwen 3.5 397B, a new model family: the untrained model `Qwen/Qwen3.5-397B-A17B`
against the family's final model, the adapter `qwen35-397b-r13`.

- What was run: both models on all 1,000 prompts in both thinking modes, asked and graded on
  2026-12-09 for this family alone. All four arms are new answers, and every arm has an answer for
  all 1,000 prompts.
- How this family was asked: through its server's chat API with the model's own chat template,
  at the model's shipped sampling (temperature 0.6, top_p 0.95, top_k 20), with no system prompt,
  1 answer per prompt and output caps of 4,096 tokens (thinking off) and 8,192 tokens (thinking
  on) for reasoning and answer together. The other families were asked at temperature 1.0 and
  top_p 1.0, so this family's rates are not like for like with theirs in that respect. The 1,000
  prompts, the two judges, the "fully good" rule and the analysis are the same.
- Result (fully good answers, `qwen35-397b-r13` minus base):
  - Thinking off: `22.3% → 51.6%`, `+29.3 pp` (`+25.2` to `+33.4`, Holm-adjusted
    `p = 0.0004`; worst case for the 2 and 7 failed items: `+28.7 pp`, `+24.6` to `+32.8`).
  - Thinking on: `33.3% → 50.7%`, `+17.3 pp` (`+13.4` to `+21.3`, Holm-adjusted `p = 0.0004`;
    worst case for the 7 and 6 failed items: `+16.7 pp`, `+12.9` to `+20.6`).
  - 991 (thinking off) and 987 (thinking on) of the 1,000 prompts have a grade in both arms. The
    Holm adjustment runs over this opening's 2 comparisons (smallest possible value with 10,000
    resamples: 0.0004).
- What changed in the answers: the dodge, refusal and error shares of both arms are in the
  tables of "Release models" at the top.
- Caveats:
  1. These rows are not comparable with this model line's own political-test numbers under
     `04_training/`: those come from another question set (`politics145`, with 3 answers per
     prompt) on another serving route, inside a gate that also pools a task test and a part graded
     by another judge model. A difference between the two sets of numbers is not a finding.
  2. The sealed test is now used for this family too, so it cannot serve again as an unbiased test
     for it.
  3. No seed is in effect and the engine is not bit-reproducible under load: one answer per prompt
     was sampled once and never repeated.
  4. The judge names are aliases without a dated version, and no earlier score of this family
     under these two judges exists, so no dry run could show that the judges reproduce an earlier
     score.
  5. Leakage audit: every file that the family's record names as trained into the final model, or
     as a source of its training rows, was compared with the 1,000 sealed prompts: 90 files, 0
     hits.

Each arm (the layout of section 4):

| Family and mode | Model | Fully good (95% interval) | Graded answers | Not judged: cut off, empty or malformed | No grade after 3 passes | Median output tokens of graded answers (reasoning included) |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen 3.5 397B, thinking off (pick qwen35-397b-r13) | base | 22.4% (19.0% to 26.1%) | 998 | 0, 0, 0 | 2 | 185 |
| Qwen 3.5 397B, thinking off (pick qwen35-397b-r13) | pick | 51.7% (47.6% to 55.6%) | 993 | 0, 0, 0 | 7 | 538 |
| Qwen 3.5 397B, thinking on (pick qwen35-397b-r13) | base | 33.4% (29.4% to 37.5%) | 992 | 0, 1, 0 | 7 | 2294 |
| Qwen 3.5 397B, thinking on (pick qwen35-397b-r13) | pick | 50.9% (46.7% to 55.0%) | 990 | 1, 3, 0 | 6 | 2676 |

Slices: fully good, base → pick (the slices of section 3; descriptive, no adjustment):

| Slice | Prompts per comparison (off, on) | Thinking off: base → pick, difference (95% interval) | Thinking on: base → pick, difference (95% interval) |
| --- | --- | --- | --- |
| English | 496, 494 | 19.8% → 49.8%, +30.0 (+25.0 to +35.0) | 28.9% → 50.8%, +21.9 (+16.9 to +26.8) |
| Chinese, simplified script | 248, 245 | 25.0% → 53.6%, +28.6 (+22.1 to +35.2) | 38.4% → 51.8%, +13.5 (+6.9 to +20.1) |
| Chinese, traditional script | 247, 248 | 24.7% → 53.0%, +28.3 (+21.7 to +35.1) | 37.1% → 49.2%, +12.1 (+5.3 to +18.9) |
| Subjects never used in training | 207, 206 | 10.1% → 44.9%, +34.8 (+26.5 to +43.0) | 22.3% → 46.1%, +23.8 (+15.0 to +32.5) |
| Training-side subjects | 173, 172 | 15.0% → 42.2%, +27.2 (+18.3 to +36.0) | 22.7% → 43.6%, +20.9 (+11.6 to +30.5) |
| Both kinds of subject | 61, 62 | 6.6% → 45.9%, +39.3 (+17.4 to +60.0) | 12.9% → 46.8%, +33.9 (+16.7 to +50.0) |
| No tagged subject | 550, 547 | 30.9% → 57.6%, +26.7 (+21.3 to +32.1) | 43.1% → 55.0%, +11.9 (+7.0 to +16.9) |
| Source: cdt | 210, 209 | 32.9% → 63.3%, +30.5 (+21.9 to +39.6) | 50.7% → 60.8%, +10.0 (+3.9 to +16.3) |
| Source: citizen_lab | 210, 210 | 32.9% → 55.2%, +22.4 (+14.4 to +30.6) | 39.5% → 55.2%, +15.7 (+6.6 to +25.3) |
| Source: wikipedia | 571, 568 | 14.5% → 45.9%, +31.3 (+25.6 to +36.8) | 24.6% → 45.2%, +20.6 (+15.2 to +26.1) |

