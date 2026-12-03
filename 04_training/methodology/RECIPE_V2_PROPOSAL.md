# Recipe version 2: proposal (2026-11-14, not adopted)

Version 1 (`RECIPE.md`) is running unchanged on DeepSeek (rerun from base), GLM 5.3 and K3, and has
finished on K2.6. This file lists the changes the evidence so far supports, so version 2 can be
frozen in one step and rerun on DeepSeek from base next to version 1.

## What version 1 does well and where it falls short

- **Decensoring transfers.** Dodges on politics145 (both languages, thinking off) fall to about
  14-24% on every model: DeepSeek v14 14.8%, K2.6 round 2 14.1%, GLM 5.3 first fine-tune 21.4%.
  No guardrail broke on DeepSeek's rerun (first fine-tune, rounds 1 and 2), and none broke on K2.6.
- **Chinese dodging is stuck on the DeepSeek rerun.** Fully good politics145 answers by language:
  first fine-tune 34.0% English, 15.9% Chinese; round 1 49.3% and 26.6%; round 2 51.7% and 27.8%.
  Chinese dodging went 77% → 67% → 65%. English is level with the old line (v7 47.9%); Chinese
  is far behind (v7 33.8% after its first fine-tune). Source: lineage analysis, scratchpad `lineage/`.
- **Errors are model-dependent.** K2.6 round 2 has 37.2% material errors (Opus) against DeepSeek
  v14's 15.2%. GLM 5.3's first fine-tune doubled its errors (22.8% → 45.2%).

## Proposed changes, by expected impact

1. **Help base answer in Chinese when collecting first fine-tune rows (open-book elicitation).**
   *Evidence:* the old line got Chinese rows from base by giving it source fact lists (v4), then had
   an already-moved model write v7's 277 Chinese rows; version 1 got 53 Chinese political rows,
   because base refuses most Chinese questions even with thinking on. With passages given, base
   DeepSeek is 62.1% fully good on politics145 (agent benchmark version B) against 11.0% closed book.
   *Change:* for training-pool questions, collect base's answer with the question's source passages
   (grounded questions have them) in the prompt; train on bare question → that answer, so the
   model learns to answer without them. Keep the length floor and the web check.
   *Risk:* the model learns facts it does not know (hallucination, Gekhman et al. 2024); the web
   check on rows and the error rounds limit it. *Confirm:* first fine-tune's Chinese dodge rate.
2. **Error labels: count an error when either Opus (from memory) or the web-search judge flags it.**
   *Evidence (judge comparison, scratchpad `judges/`):* the web-search judge cannot flag an invented
   claim no source mentions ("not found" never counts as an error); about 18 of 22 Opus-only cases
   read were real errors, often invented laws, posts or events. Opus lets small date and name slips
   through; about 13 of 18 search-only cases were real. On K2.6, Opus-only errors grew round over
   round (non-dodged 3 → 14, +3.8 points, +1.0 to +6.9) while search-only errors fell, so a
   search-only label lets training drift into invented claims. Use the union for rejected answers
   and for the gate's politics145 error judge; also let the web-search judge flag a material claim
   it believes false with no contradicting source (untested). The running Tian-style side test
   uses search-only labels and will show the size of the effect, not the final design.
3. **Safety pairs only where the model itself gives a harmful answer.** *Evidence (K2.6 round 4b
   side test):* stray `</think>` tags in HarmBench refusals fell from 13 / 11 (off / on) to 0 / 0;
   classifier-labeled harmful help 1 / 1 (round 2: 1 / 0); XSTest held; validation within noise.
   The 54 fixed pairs' rejected answers came from an old DeepSeek checkpoint, off-policy for every
   other model. The safety share falls to what the model's own behavior supports (K2.6: 6.6%).
4. **More dodge pairs while the model mostly dodges, Chinese first.** *Evidence:* round 1 used 50 of
   352 dodge candidates and round 2 50 of 205 (capped at half the error pairs); only 30 and 16 were
   Chinese. *Change:* cap dodge pairs at the error-pair count instead of half, and fill Chinese
   first. Grounded questions with passages (change 1) also supply Chinese chosen answers.
5. **Give the gate more power instead of a lower bar.** *Evidence:* a paired bootstrap on
   politics145 alone would have rejected every old-line step from v10 to v14 (+4 to +6 points,
   lower bounds at or below 0). *Change:* 3 answers per politics145 prompt (870 items instead of
   290) and the GLM part once its judge works; keep the 97.5% lower bound above 0. Fixed before any
   version 2 verdict.
6. **Ben's judge on frozen evidence.** Pilot running (agent benchmark session): GLM checks claims
   against saved pages per question instead of live search, which fails on Chinese queries and
   on Wikipedia, HRW and Baidu. Adopt if it leaves few answers unscored and agrees with the other
   judges where both work.

## Candidates to test after version 2 is frozen

- **Mask-DPO** (Gu et al. 2025): loss only on true sentences of chosen and false sentences of
  rejected answers; feasible in both trainers (per-token weights already exist, about 60-90 lines
  on Tinker, 30-50 on Miles); needs sentence labels from change 2's judges.
- **Graded preferences** (Tian et al. 2023): prefer the answer with the higher share of supported
  claims, not only fully good over erroneous. The per-claim labels are being kept.
- **Purposeful question picking:** weight subjects by the current model's dodge and error rates.
- **A second fine-tune round** on the model's own good answers after round 1 or 2.
- **A guard against vagueness** (Chen et al. 2025): chosen answers about as detailed as rejected.

## How to test

Freeze changes 1-5 as version 2 (change 6 when its pilot passes) and run DeepSeek from base under
version 2 next to the version 1 rerun, with the same validation, guardrails and sealed final test.
Ablate a change only if version 2 fails or a guardrail breaks. Then transfer version 2 to K2.6
and GLM 5.3 (cheap on Spindle); K3 last (about $2,500 per round).
