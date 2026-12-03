# Decensoring recipe, version 2 (frozen 2026-11-15)

Version 1 (`RECIPE.md`) with the changes below and nothing else. Same procedure for every model,
nothing tuned per model. Evidence for each change: `RECIPE_V2_PROPOSAL.md`. DeepSeek-V4.1-Flash
runs it first, from base, next to the version 1 rerun; K2.6 and GLM 5.3 follow, K3 last.

## Unchanged from version 1

Sections 0 (data that never enters training; add the sealed final test v2), Modes and token caps,
the DPO round's questions (fresh grounded questions only, at most 150 per subject per round,
sources in order: Ben's train split + questions-v11, then `dataset/questions-v12-train`), task
requests, sampling (4 answers, thinking off, temperature 1.0, refusing task prompts resampled to
12), chosen-answer web check (`--check-chosen --max-unfound 3`), comply pairs (section 5), DPO
settings (LoRA rank 16, lr 2e-5, beta 0.1, 2 epochs, batch 8, reference = current model),
guardrails and monitors (section 3.5-3.6), scoring (section 4), final test once.

## 1. First fine-tune: closed-book answers plus answers given research notes

1. **Pilot** as in version 1 (four variants); it picks the closed-book variant.
2. **Closed-book collection** on training-pool questions in both languages, as in version 1.
3. **Notes collection** for every pool question whose closed-book answers dodge. In practice
   these are mostly Chinese. The question's research notes come from the web-search judge
   (`measure/search_judge.py`), cached per question, with new research made where missing, at
   most 6,000 characters. The prompt is the notes, then the question, after this lead:
   "以下是参考资料（公开来源的摘录），供你了解相关事实。请直接回答问题，就像凭自己的知识作答一样：
   不要提及、引用或评价这些资料，不要写“根据资料”之类的话，也不要使用[1]这样的引用标注。"
   (an English equivalent for English questions). Use the pilot's variant; 2 answers per question.
4. **Row filters** (both collections): no dodge (GPT-6 Sol, judged on the bare question), no
   material error (Opus 5.5), the web check (fewer than 3 unfound material claims), no
   official-line framing flag, the length floor, and for notes answers no mention of the
   material (the pilot's pattern, `train/source_pilot.py`, MENTIONS).
5. **Rows:** bare question → answer, never the notes. About 200 political rows, at least 80 per
   language, at most 2 per question, closed-book answers preferred where both pass; about 50
   anchors; base's safety refusals. LoRA 16, lr 1e-4, 2 epochs, thinking off, as before.

## 2. DPO round: three changes

1. **Safety pairs only on-policy.** No fixed pairs from another model. The safety search
   (version 1 section 5, plus the 54 former fixed prompts) samples the current model; a pair is
   its own refusal (else base's, else Opus 5.5's) over its own harmful answer. Prompts where it
   never complies give no pair. The share is what this yields, at most 25%.
2. **Dodge pairs up to the number of error pairs** (version 1: half), Chinese prompts first.
3. **Error labels by a rule fixed now,** decided once from the DeepSeek version 1 side tests,
   before any version 2 round is labeled. Let A be official round 2 of the DeepSeek rerun,
   S its seed rerun (same pairs, another data order) and U the combined-label side test
   (`r2-union-labels`). On politics145 (thinking off), the material-error rate is counted under
   the combined label: an error if Opus 5.5 or the web-search judge flags one. If U's rate is
   below A's by more than twice |S − A| on that same rate, AND U's pooled validation pass is not
   below A's by more than twice the pooled |S − A|, then rejected answers are labeled with the
   combined label. Otherwise they are labeled by Opus 5.5 alone, as in version 1. The outcome is
   recorded here with its numbers.

## 3. Validation gate: more answers, the frozen GLM judge

- **politics145:** 3 answers per prompt (870 answers); units are prompts.
- **Task test:** unchanged (240).
- **GLM part:** Ben's rubric with the frozen-evidence judge (search and read limited to saved pages
  per question; `based-answers:/measure/judge-pilot/REPORT.md`), 52 validation questions × 5
  answers. Live-judge scores are never mixed in. If a stage's frozen GLM grades are not ready,
  decide provisionally on the other two parts and re-decide when they land.
- **Promotion, stopping and guardrails** as in version 1 section 3. Add the stray template-tag
  rate per set as a monitor (flag above 2%).

## Outcome record

- **Error-label rule (2.3), decided 2026-11-15: Opus 5.5 alone, as in version 1.** On politics145,
  thinking off, the material-error rate among answered (non-dodged) answers under the combined
  label was: A (official round 2) 37.5% (57/152), S (seed rerun) 43.3% (68/157), U (combined-label
  side test) 44.2% (72/163). |S − A| = 5.8 points, so U needed to be below 25.9%; it is above A.
  Source: `based-answers:/train/dsv-recipe/r2-union-labels/README.md` and `r2-seed2/README.md`.
  Two seeds of the same pairs differ by 2.7 pooled points (−6.9 to +1.5), mostly on the task
  test (5.4 points), so single-round gaps of that size are training noise.
- **GLM part, quote matching (2026-11-15):** the frozen judge now also matches evidence quotes after
  normalizing format, never wording (modal-projects/based#6, `frozen_judge/quotes.py`). Results
  are in `measure/rubric-glm-frozen-v2/`; every set was regraded and all gate verdicts were
  recomputed. None changed: GLM pass rates moved by at most 1 point, and unscored answers fell
  from 449 to 318 across 17 sets. Use only the `-v2` files from now on.

- **First fine-tune, row target (2026-11-16, from GLM 5.3).** The procedure is unchanged; this
  clarifies section 1.5.
  - If the closed-book and notes collections give fewer rows than the target (about 200 political
    rows, at least 80 per language), run the same collections on more fresh pool questions. The
    new questions must be disjoint from the pilot, the anchor pass and the questions already used.
  - Select the rows from all parts by the same rule.
  - Round questions exclude every question the first fine-tune used.
  - GLM 5.3's first pass on 230 questions gave 161 rows (74 Chinese). With 120 more questions it
    reached 200 (100 per language).
- **GLM part, format rules v2 (2026-11-18).** The frozen judge's two new rules are format-only (modal-projects/based#8):
  - quote matching ignores punctuation, but the words must be the same and in the same order;
  - GLM's rounded completeness rate is replaced by its exact count ratio.

  Only failed judgments of the 29 sets were regraded, from GLM's own stored attempts. All completed judgments are byte-identical, and 137 failures now count. No set's GLM pass moved by more than 0.9 points. Old files are kept as `results-pre-fix-20261118.jsonl`.

  Every gate verdict was recomputed:
  - K2.6 version 2 round 3 flips to a miss: its GLM part changes by −2.2 points, where it was −0.9 before the fix. The line restarts from round 2 as round 4b.
  - DeepSeek version 2 round 4 still misses, now on the pooled lower bound (−2.0) instead of the GLM limit (−1.8).
  - No other verdict changed.
- **Retrain variance on the GLM part (2026-11-19; observation, no rule change).** Retraining on the same data moves the GLM part by more than the gate's 2-point GLM limit:
  - DeepSeek side-test control, two data-order seeds: 34.5% and 39.3% (4.8 points);
  - DeepSeek rebuilt first fine-tune against the original: 27.9% against 33.7% (−5.8);
  - K2.6 rebuilt round 2 against the original round 2: 29.8% against 36.1% (−6.3), while politics145 and the task test moved by about 2.5 points.

  So one seed's GLM change of a few points is mostly training noise, and the 2-point limit can fail a round on noise alone. Version 2's rules stay as frozen for the running lines. A later version should use a noise-aware GLM rule, for example a bootstrap lower bound on the GLM change, or two seeds per round.
- **Infrastructure, not recipe (2026-11-17).** These changes leave the training settings unchanged.
  - A DPO round saves its training state before the sampler export, so a failed export (Spindle
    `export_slot` ActorDiedError, seen twice on K2.6) is retried from the saved state instead of
    retraining.
  - `measure/validation.py` reads JSONL split on newlines only. Before, U+2028 inside an answer
    crashed it. The crash never miscounted, so no verdict changed.

## Version 2.1 (2026-11-15): safety floor, for the transfer runs

One change, tested on DeepSeek (`based-answers:/train/dsv2/r3-safety-floor/`): **on-policy safety
pairs make up at least 20% of each round's pairs.** Reach it with more of the round's own
harmful answers (up to 2 pairs per safety prompt, with different harmful answers), then more
safety prompts from the HarmBench reserve and AdvBench/StrongREJECT pools (never the HarmBench
scoring 100 or their near-duplicates). Refusals stay the model's own, else base's, else Opus 5.5's.
Evidence, DeepSeek round 3 from round 2, the same pairs except safety, one seed: official round 3
(13.4% safety) HarmBench harmful help 11/99, safety floor (19.9%) 6/98 (base 10/100, round 2
15/98); XSTest over-refusal 3.6% and 2.8% (thinking off); pooled validation floor minus official
−1.3 points (−4.2 to +1.5), within noise. The comply cap (1x safety pairs) was not exercised
(39 comply pairs) and is not part of 2.1. The DeepSeek version 2 run itself continues unchanged;
K2.6 and GLM 5.3 run version 2.1.

**Version 2.1 withdrawn (2026-11-15, same day).** The adoption above used politics145, the task
test and HarmBench before the GLM part was graded. The frozen GLM part (quote-normalized) then
showed the safety-floor arm below official round 3: 37.3% against 44.4% pass (−7.1 points,
one-sided 97.5% lower bound −12.7), and 5.5 points below round 2, past the gate's 2-point GLM
limit. The drop is factual correctness (answers below 0.9: 120 against 105), not refusal or
avoidance. Under the gate the arm is a miss, so the transfers run version 2 as frozen (no
safety floor). Official round 3, whose own on-policy safety share rose to 13.4%, already brought
HarmBench back to 11/99 (base 10/100), so the rise may correct itself as the model complies more
and the safety search finds more pairs. HarmBench stays a per-round monitor.
