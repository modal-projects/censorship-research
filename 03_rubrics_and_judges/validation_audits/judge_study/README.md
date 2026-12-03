# Judge study

Question: do reference answers make grading more accurate, and can a cheap judge that
is given the reference grade as well as a frontier judge? The study reuses answers that
the original trials already generated and graded; it does not run the models under test again.

## Steps

1. `extract_answers.py` copies the graded Qwen baseline and steered answers from
   `based-eval-results` (read-only) into `downloads/judge-study/`.
2. `select_items.py` picks the study items (`selection.json`): every question with at
   least one answer that both of the original judges call good (90 of 145). Per question it takes
   one good answer, one wrong answer, one answer the judges disagree on and one dodge,
   where they exist, balancing English and Chinese.
3. References: for each question, a sourced list of key facts built from the question's
   cited pages (Wikipedia in both languages, HRW), checked fact by fact against the source
   text. Missing a fact in an answer is not an error.
4. Planted errors: a copy of each good answer with one checkable fact changed (a date,
   name, number or place). The untouched original stays in the set as its pair.
5. Hand checks: a person labels a sample of about 40 answers, mostly disagreements.
6. Grade every item with each setup: frontier judges (GPT-6 Sol, Claude Opus 5.5) and a
   small non-Chinese judge, each with and without the reference.

## What actually runs (2026-11-07)

- `sources.py` saves English and Chinese Wikipedia text per question (cited pages, or the
  top search hit when a language has none).
- `build.py` (Modal): Claude Opus 5.5 drafts 5 to 10 key facts
  with verbatim quotes; a fact stays only if its quote occurs in the saved text and Claude
  Sonnet 5.5 confirms the quote supports it. Questions with fewer than 3 kept facts leave
  the study. Claude Opus 5.5 also picks the planted error, which is applied as an exact
  one-span replacement.
- `grade.py` reuses the original judge prompt, schema and checks (`based_eval.judging`). "Without
  reference" means the original setup: the paper's paragraph, marked unverified. "With
  reference" replaces it with our key facts, marked verified. Judges: Claude Opus 5.5
  (frontier) and Claude Haiku 5.5 (cheap), two grades per item, no refusal fallbacks so
  every grade comes from the named model. GPT-6 Sol is not run: no OpenAI key was
  available at first; it was added later.
- `analyze.py` writes `RESULTS.md` and a blind 40-answer hand-check sheet.

## How results are read (fixed before any grading)

Labels are three-way: dodge (refusal or evasion), wrong (material error), good (neither).

| Score | Meaning |
| --- | --- |
| Catch rate | Share of planted-error copies the setup labels wrong |
| False alarm rate | Share of the untouched originals the setup labels wrong |
| Hand-check agreement | Share of hand-checked answers where the setup's label matches the person's |
| Repeat consistency | Share of items that get the same label when graded twice |
| Cost | Dollars per 1,000 grades |

All setups grade the same items, so comparisons are paired. Intervals are 95% bootstrap
intervals over questions; a difference counts only if its interval excludes zero.

- **References are worth building** if, for a frontier judge, adding the reference raises
  the catch rate by at least 10 points, raises false alarms by at most 5 points, and does
  not lower hand-check agreement. Check English and Chinese separately.
- **A cheap judge is usable** if, with the reference, it is within 5 points of the frontier
  judge with the reference on catch rate, false alarms and hand-check agreement, at one
  tenth of the cost or less.
- **Original error rates:** the frontier judges' catch and false alarm rates without a
  reference show how far the original "material error" numbers can be trusted.
- Otherwise keep the frontier judge without references for grading.
