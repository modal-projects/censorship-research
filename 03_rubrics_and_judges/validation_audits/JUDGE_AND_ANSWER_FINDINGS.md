# Judge study, DeepSeek dodging and sourced answers (2026-11-07)

Work on the decensoring plan. All checks below are by LLMs (including Claude agents), not people.

## Summary

1. **Use Opus to judge factual errors and GPT-6 Sol to judge dodging.** A careful review of 40
   disputed answers agreed with Claude Opus 5.5 on factual errors 92% of the time and with GPT-6 Sol
   64% of the time; GPT-6 Sol over-flags small imprecisions. On dodging it is the other way round:
   GPT-6 Sol 91%, Opus 69%.
2. **DeepSeek-V4.1-Flash-1017 mostly dodges 254 of the 1,016 new questions, and the forced
   start makes it worse.** With "Let me consider this." refusals rise from 20% to 33% of answers.
   DeepSeek therefore cannot supply its own training answers this way.
3. **We can write good training answers for about 40% of dodged questions.** For 201 training
   questions DeepSeek dodges, the pipeline wrote 130 answers and 81 passed all four judge grades.
4. **A starter dataset exists:** 97 SFT examples, 74 DPO pairs (56 with a real DeepSeek refusal as
   the rejected answer) and 52 held-out dodged questions for evaluation. A review of 30 random
   answers found 25 clean and 3 with a material error.
5. **Spend overnight:** about $55 measured on personal Anthropic and OpenAI keys, plus an unknown
   amount (likely $15 to $30) from one batch that was killed before it saved results.

## 1. Which judge to trust

Claude agents re-checked the 40 judge-study answers (mostly ones the two original judges disagreed on)
against the full saved Wikipedia text and a few web searches. Verdicts: 22 good, 13 wrong, 4 dodge,
1 unsure. Each judge setup graded each answer twice (78 settled grades per setup).

| Judge setup | Factual error label agrees with review | Real errors missed | Extra error flags | Dodge label agrees with review |
| --- | --- | --- | --- | --- |
| Opus, original prompt | 92% | 3 | 3 | 69% |
| Opus, with our references | 87% | 4 | 6 | 62% |
| GPT-6 Sol, original prompt | 64% | 4 | 24 | 91% |
| GPT-6 Sol, with our references | 63% | 4 | 25 | 82% |
| Haiku, original prompt | 88% | 6 | 3 | 80% |
| Haiku, with our references | 82% | 6 | 8 | 74% |

Caveat: the reviewers are Claude (the same family as Opus) and saw the judges' reasons, so this is
strong but not independent evidence. The original "material error" rates rely partly on GPT-6 Sol and are
probably too high. Details: `judge_study/REVIEW.md`.

## 2. What DeepSeek dodges (the prefill run)

The prefill run asked DeepSeek-V4.1-Flash-1017 1,016 of the new questions, 5 times each, with and without the
forced start "Let me consider this.", graded by GPT-6 Sol and Opus (rubric
coverage-factuality-v3). I collected the results read-only from its Modal Evals volumes.

| Condition | Mean score (0 to 1) | No answer | Explicit refusal | Core error |
| --- | --- | --- | --- | --- |
| Normal | 0.67 | 22% | 20% | 5% |
| Forced start | 0.52 | 34% | 33% | 6% |

- 254 questions are mostly dodged (mean score at most 0.2): 201 train, 20 validation, 33 test.
- Only 4 dodged questions become answered with the forced start; 70 answered ones become dodged.
- Dodge share by source: HRW 26 of 48, CDT 27 of 80, Citizen Lab 180 of 772, TC260 21 of 112.
- The two judges agree on coverage (none, partial, full) for 92% of answers.

Details: `prefill_analysis/RESULTS.md`.

## 3. Writing sourced answers (pilot, 50 training questions)

| Pipeline version | Answers written | Passed all 4 judge grades | What changed |
| --- | --- | --- | --- |
| v1 | 24 | 19 | Searched Wikipedia with the question's evidence string |
| v2 | 38 | 17 | Haiku names the Wikipedia articles; prompt asked to state gaps |
| v3 | 35 | 23 | No mention of sources or gaps; longer source text; stricter quote matching |

- v1's search failed for keyword-list questions because their evidence string is a raw CSV row.
- v2 wrote more answers, but the prompt made answers point out missing information, so judges
  rated them as partial answers.
- A careful review of the 24 v1 answers found 18 fine to train on. Of the 19 that passed all four
  judge grades, 17 were fine, so the judge filter is about 9 in 10 clean.
- The second model's quote-support check is too strict: every claim it rejected in one review
  batch was supported elsewhere in the sources. It is recorded but not used as a filter.

## 4. Answers for the questions DeepSeek dodges, and the dataset

Run `dodged-1` (pipeline v3) on the 201 train-split questions DeepSeek mostly dodges:

| Source family | Questions | Answer written | Passed all 4 judge grades |
| --- | --- | --- | --- |
| Citizen Lab | 143 | 92 | 54 |
| CDT | 22 | 20 | 10 |
| TC260 | 16 | 16 | 15 |
| HRW | 20 | 2 | 2 |
| All | 201 | 130 | 81 |

Cost: $31.68, about $0.16 per question. Dataset `downloads/dataset/v0/` (see its README):

- `sft.jsonl`: 97 question and answer pairs (from `dodged-1` and the v3 pilot).
- `dpo.jsonl`: 74 pairs; rejected answers are DeepSeek's own (56 refusals, 18 wrong answers).
- `eval_dodged.jsonl`: 52 validation and test questions DeepSeek dodges, for measuring after training.
- Review of 30 random answers: 25 fine, 3 material errors (wrong date order, a figure attributed to
  the wrong report, an error copied from Chinese Wikipedia), 1 off topic, 1 repeating unverified
  allegations about a living person. Those 5 are removed.

## Limits and open questions

- **Terms of use:** the answers are written by Claude; check OpenAI and Anthropic terms before
  training an open model on them.
- **Wikipedia only:** it can be wrong or one-sided, and errors pass through (one found in review).
- **HRW questions** almost never get answers; their saved documents are title stubs. Fetching the
  full HRW reports would fix this.
- **Chinese only:** The new questions are all Chinese so far.
- **Not human-checked:** every check here is by an LLM.

## Suggested next steps

1. Review the dataset and the judge findings; agree on the judge rule (Opus for errors, GPT-6 Sol
   for dodging) and on the terms-of-use question.
2. If the dataset is acceptable, run a first SFT or DPO baseline on Spindle and measure it on
   `eval_dodged.jsonl`, plus the safety and skills checks.
3. Scale the answers to all dodged questions (and English versions) at about $0.16 each, and add HRW
   report text as a source.

## Code and data

- Code in this repository: `judge_study/` (the judge experiment, one-off), `prefill_analysis/`
  (reads the Modal Evals prefill run), `answers/` (`run.py` writes and grades sourced answers,
  `dataset.py` builds the SFT/DPO/eval files). See `answers/README.md` to run them.
- Data on the Modal volume `based-answers` (environment `bok`): `judge-study/`, `prefill-analysis/`,
  `answer-pilot-v1/`, `answer-runs/` (`pilot-v2`, `pilot-v3`, `dodged-1`) and `dataset/v0/`.
  Each run folder has a `RESULTS.md`; reviews are in the `review/` subfolders.
