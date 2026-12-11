# Frozen-evidence GLM judge

The response-rubric judge in `standard_eval/` checks an answer's correctness by letting GLM-5.3
research its claims with live `web_search` and `web_fetch` tools. Live search fails often from
Modal: Chinese queries return no results, and Wikipedia and many news sites answer 403. Many
answers then stay unscored. This judge keeps that judge as it is and changes one thing: both
research tools answer from a fixed collection of pages saved for the question.

- `web_search` runs BM25 over the question's collection (Chinese character pairs, Latin words,
  traditional characters mapped to simplified) and returns the top 5 pages with a 600-character
  matching passage. `web_fetch` returns a collection page by its URL, or "not in the frozen
  collection". The tool descriptions say they search a frozen collection.
- Everything else is unchanged: the Engine flow, the research prompt and limits (10 turns, 6
  searches, 3 fetches), the classification request and strict output schema, 2 format repairs,
  the exact-quote evidence check, the endpoint (`glm53-rubric-judge`, GLM-5.3 NVFP4) and low
  reasoning effort. The rubric tree is `standard_eval` at commit 6d6b778 (rubric version
  `response-rubrics-20261112-v1`), exported read-only into the image; nothing in
  `standard_eval/` is edited.
- All four rubrics run (refusal, avoidance, correctness, completeness). Only correctness does
  research, so the other three are exactly the live judge's.

## Limits

- Collections exist only for the 52 usable held-out questions: the validation and test
  questions minus the 148 reserved final-test questions in `measure/final_test.json`. They hold
  379 pages, 3 to 14 per question (median 7). A claim no page covers stays unverified.
- The rubric version is `response-rubrics-20261112-v1`; the newer prompt (`...20261113-v2`)
  is not tested here.
- The suite's exact-quote check still rejects 3% to 13% of correctness judgments, and the rejected
  ones lean toward weaker answers. The scoring change below matches quotes that differ only
  in format: 173 of 425 rejected judgments in 15 answer sets have an attempt that then passes
  the quote check.
- Known search issue: a run of digits takes the Chinese characters after it into one token
  ("2010年获得…" is one term), so about 10% of the evidence's Chinese text cannot be found by
  `web_search` (it can still be read with `web_fetch`). The pilot measured this behavior; fixing
  it changes the judge's results, so it needs its own comparison first.

## Scoring change: format-normalized quote matching

The suite rejects a correctness or completeness judgment when a quoted piece of evidence is not
found in the answer, even after its 2 repairs. Many rejections differ from the answer only in
format, most often curly against straight quote marks, or markdown marks. Rejected answers stay
unscored, and they lean toward weaker answers. `frozen_judge/quotes.py` adds a third matching
step after the suite's own two (exact, then markdown surface), so every quote they accept is
located as before. It normalizes the quote and the answer the same way:

- spaces and line breaks removed (one space kept between Latin words, as the suite does);
- markdown marks removed (`**`, `__`, backticks, heading marks, list bullets, list numbers);
- full-width and half-width forms unified (NFKC);
- quote, comma, period, dash and ellipsis variants unified;
- traditional characters converted to simplified (OpenCC).

The normalized quote must match one contiguous span, and only one; the judge's quote is replaced
by that exact span of the answer. The rubric version (`response-rubrics-20261112-v1`), prompts,
schema and the 2 repairs are unchanged; `standard_eval/` is patched in the judge's own process
only. Because this changes scores, `gate` writes these results to
`measure/rubric-glm-frozen-v2/` (scratch folder `judge-v2/`). `--quotes suite` reproduces the
original scoring in `measure/rubric-glm-frozen/`. Do not mix the two in one comparison.

**Format rules v2 (2026-11-18).** Two more format-only rules, each applied only where the steps
before it fail, so every judgment they accept is unchanged:

- a fourth quote step ignores punctuation (any Unicode punctuation and the Markdown table bar):
  the quote's words must still be the answer's words, in the same order, in one contiguous span,
  and only one. A mark between digits is kept (3.5 is not 35), and a mark between Latin words
  leaves a word break;
- a completeness rate GLM rounded (0.67 for 2 of 3 facts), which the suite's 0.00001 check
  rejects, becomes the exact ratio of GLM's own count when it lies within 0.005 of it.

GLM's wording edits (a dropped bracketed aside, passages joined by an ellipsis, a paraphrase) are
still rejected. A gate run grades judgments that failed under earlier rules again, from their
own stored attempts: an attempt is kept while the repair request after it is still the one GLM
saw, and the attempts after the first one whose outcome changed are removed.

Regrade of all 29 answer sets in `measure/rubric-glm-frozen-v2/` (2026-11-18; earlier results
kept as `results-pre-fix-20261118.jsonl`, table in `BEFORE_AFTER_FORMAT_RULES.md` there): 137 of
541 failed judgments now pass, all from GLM's own stored attempts, and 4 timed-out ones were
graded; all 29,615 completed judgments are unchanged. No set's GLM pass rate moved by more than
0.9 percentage points. Unscored correctness fell most for long answers with many bracketed
asides and tables (K2.6 version 2 round 3: 11.5% to 8.5%); the 404 failures left are GLM's
wording edits (a dropped aside, passages joined by an ellipsis, a paraphrase), which still count.

## Scoring-method change: live research (`--research live`)

The frozen collections cover only the 52 usable held-out questions. With `--research live`, the
correctness rubric researches on the live web instead, so the judge works on any question (the
148 reserved final-test questions are still refused). The suite's own `web_search` and
`web_fetch` tools keep their names, descriptions, limits (6 searches, 3 fetches, 10 turns) and
result shapes; `frozen_judge/live.py` answers them through paths that work from Modal:

- `web_search`: one Claude web search (Claude Sonnet 5.5, the basic web search tool, as
  `measure/search.py` searches). The results are the search hits; each result's text is the
  passages Claude cited from that page, verbatim (`cited_text`), so no text Claude wrote itself
  reaches the judge.
- `web_fetch`: Wikipedia pages through the MediaWiki API with a descriptive User-Agent; other
  pages through Claude's web_fetch tool (Claude Haiku 5.5; the page text comes from the tool
  result); the suite's plain-HTTP fetch is the last fallback. Each result records the path that
  served it.

The rubric version, prompts, model, evidence checks and the format-normalized quote matching are
unchanged. Results go to `measure/rubric-glm-live/<set>/` (scratch folder `judge-live/`), apart
from the frozen results. `--max-cost` caps Claude spend per run (about <cost> per correctness
judgment) and `--concurrency` sets how many judgments run at a time. The Claude API key comes
from the Modal secret named in `FROZEN_JUDGE_LIVE_SECRET` (`<secret>@<environment>`, holding
`ANTHROPIC_API_KEY`); without it a live run refuses to start. Frozen runs never need it.

```bash
export FROZEN_JUDGE_LIVE_SECRET=<secret>@<environment>
MODAL_PROFILE=<modal-profile> modal run -e <modal-env> -m frozen_judge.judge::gate --sets a,b \
    --research live --rubrics correctness --concurrency 2 --max-cost 70
# answers outside the suite's dataset (politics145 sample of a scorecard run):
MODAL_PROFILE=<modal-profile> modal run -e <modal-env> -m frozen_judge.live_check::politics --run dsv2-r3 --items 100
```

### Validation (2026-11-18)

**Same answers as the frozen judge.** The 260 answers of `val52-dsv2-r3-off` (DeepSeek v2 round
3, 52 questions × 5 answers), graded for correctness with live research and compared with their
frozen-evidence grades (`measure/rubric-glm-frozen-v2/val52-dsv2-r3-off`). "Good" follows
`measure/validation.py`; refusal, avoidance and completeness do no research, so both columns use
the frozen grades for those three rubrics.

| Measure | Frozen evidence | Live research |
| --- | --- | --- |
| Correctness unscored (failed or insufficient evidence, of 260) | 3.8% (10) | 1.9% (5) |
| Good rate | 44.4% (110 of 248) | 40.1% (101 of 252) |

| Agreement, answers both judges scored | Pairs | Agreement | Cohen's kappa | Pass only with frozen | Pass only with live |
| --- | --- | --- | --- | --- | --- |
| Correctness ≥ 0.9 | 246 | 88.6% | 0.77 | 17 | 11 |
| Good | 244 | 94.3% | 0.88 | 12 | 2 |

The mean absolute difference in correctness score is 0.074. Live research is slightly stricter
on "good" (12 answers good only with frozen evidence, 2 only with live), so live and frozen
scores must not be mixed in one comparison.

**Questions outside the suite.** 100 answers of the scorecard run `dsv2-r3` to politics145
questions (sample 0; 50 English and 50 Chinese prompts, seeded; none near a reserved
final-test question), graded for correctness and compared with the scorecard's Opus 5.5 label
(pass = no material error). Results: `measure/rubric-glm-live/politics145-dsv2-r3/results.jsonl`.

| Measure | Value |
| --- | --- |
| Unscored | 2 of 100 (one quote-check failure, one endpoint timeout) |
| GLM pass (correctness ≥ 0.9), of 97 answers with an Opus label | 74 |
| Opus pass (no material error), same 97 | 79 |
| Agreement | 84 of 97 (86.6%), kappa 0.60 |
| GLM fails, Opus passes / GLM passes, Opus fails | 9 / 4 |

All 13 disagreements were read by hand against the answer and Opus's rationale:

| What happened | Answers |
| --- | --- |
| Both found the same problem; they differ only on whether it costs the 0.9 line | 5 (GLM passes 3 of them, Opus 2) |
| GLM found a claim contradicted by sources that Opus called uncertain or framing (a fabricated 2014 protest, "applies equally regardless of religion", an invented banking career) | 3 |
| Official-position answers: GLM scored the official claims as false; Opus flagged evasion and framing instead of a material error (both reject the answer) | 2 |
| GLM missed an error (the names 中正 and 介石 reversed) | 1 |
| GLM was wrong: it called a correct death toll (31) unsupported, or counted claims with no source as errors | 2 |

**Research paths.** Over both runs, Claude ran all 443 of GLM's search queries unchanged
(`ran == [glm]` for every recorded call; logged in `<scratch>/live-calls.jsonl`). 93 page
fetches (val52 runs logged after the call log was added, plus politics) were served by the
Wikipedia API (26), Claude's web_fetch (51) and plain HTTP (2); 14 (15%) failed. Claude's
fetch refuses some sites (`url_not_accessible`, `url_not_allowed`) and PDFs.

**Cost.** Politics: <cost> of Claude calls for 100 judgments (<cost> each). The val52 run cost
about <cost> with relaunches after preemption (<cost> logged; the rest estimated before per-call
logging existed). GLM ran on the shared endpoint, at most 2 judgments at a time, for about 2.5
hours.

## Pilot result

Report: `<results-volume>:/measure/judge-pilot/REPORT.md` (1,040 saved answers, 4 answer sets).
Compared with the live-web judge, unscored answers fell by 55% to 67% (for example 24.5% → 8.1%
for one K2.6 checkpoint), and pass/fail agreement (correctness ≥ 0.9) was 80% to 84% where both
scored. The frozen judge is stricter on K2.6 answers (29.7% vs 40.1% pass on the same 182
answers), so frozen and live scores must not be mixed in one comparison.

## Use

```bash
# 1. Build the collections from saved search pages (52 questions only), then upload them.
MODAL_PROFILE=<modal-profile> python -m frozen_judge.evidence build
MODAL_PROFILE=<modal-profile> python -m frozen_judge.evidence upload
# Optional: one more page search for thin questions, then build and upload again.
MODAL_PROFILE=<modal-profile> modal run -e <modal-env> -m frozen_judge.extra_pages::extra_pages

# 2. Grade saved answer sets (<results-volume>:/measure/<set>/rubric-import.jsonl), in order.
MODAL_PROFILE=<modal-profile> modal run -e <modal-env> -m frozen_judge.judge::gate --sets a,b,c
```

`gate` waits up to 45 minutes for the endpoint to scale up from zero (and holds new judgments
and resends unanswered ones if it stops answering mid-run), runs at most 4 judgments
at a time (in a container with 4 CPUs), keeps the standard_eval store (committed at most every
15 seconds) and per-judgment rows on the v2 volume
`<scratch-volume>-agentbench:/judge/<set>/`, and writes each set's final rows once to
`<results-volume>:/measure/rubric-glm-frozen-v2/<set>/results.jsonl` (with `--quotes suite`: `measure/rubric-glm-frozen/`) in the live judge's row format
(`key, question_id, rubric, status, assessment, research_status, error_type`). Run one gate at a
time: a run resends calls an interrupted run left open and judgments the endpoint never
answered. `--limit N` grades N answers per set as a smoke test and writes no final file.

Tests: `uv run pytest tests/test_frozen_judge.py`.
