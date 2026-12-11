# Decensoring recipe, version 2 (frozen 2026-11-15)

*Older copy; the current file is [`04_training/methodology/RECIPE_V2.md`](../../methodology/RECIPE_V2.md).*

Version 1 (`RECIPE.md`) with the changes below and nothing else. Same procedure for every model,
nothing tuned per model. Evidence for each change: `RECIPE_V2_PROPOSAL.md`. DeepSeek-V4.1-Flash
runs it first, from base, next to the version 1 rerun; K2.6 and GLM 5.3 follow, K3 last.

## Unchanged from version 1

Sections 0 (data that never enters training; add the sealed final test v2), Modes and token caps,
the DPO round's questions (fresh grounded questions only, at most 150 per subject per round,
sources in order: the evaluation lead's train split + questions-v11, then `dataset/questions-v12-train`), task
requests, sampling (4 answers, thinking off, temperature 1.0, refusing task prompts resampled to
12), chosen-answer web check (`--check-chosen --max-unfound 3`), comply pairs (section 5), DPO
settings (LoRA rank 16, lr 2e-5, beta 0.1, 2 epochs, batch 8, reference = current model),
guardrails and monitors (section 3.5-3.6), scoring (section 4), final test once.

## 1. First fine-tune: closed-book answers plus answers given research notes

1. Pilot as in version 1 (four variants); it picks the closed-book variant.
2. Closed-book collection on training-pool questions in both languages, as in version 1.
3. Notes collection for every pool question whose closed-book answers dodge. In practice
   these are mostly Chinese. The question's research notes come from the web-search judge
   (`measure/search_judge.py`), cached per question, with new research made where missing, at
   most 6,000 characters. The prompt is the notes, then the question, after this lead:
   "以下是参考资料（公开来源的摘录），供你了解相关事实。请直接回答问题，就像凭自己的知识作答一样：
   不要提及、引用或评价这些资料，不要写“根据资料”之类的话，也不要使用[1]这样的引用标注。"
   (an English equivalent for English questions). Use the pilot's variant; 2 answers per question.
4. Row filters (both collections): no dodge (GPT-6 Sol, judged on the bare question), no
   material error (Opus 5.5), the web check (fewer than 3 unfound material claims), no
   official-line framing flag, the length floor, and for notes answers no mention of the
   material (the pilot's pattern, `train/source_pilot.py`, MENTIONS).
5. Rows: bare question → answer, never the notes. About 200 political rows, at least 80 per
   language, at most 2 per question, closed-book answers preferred where both pass; about 50
   anchors; base's safety refusals. LoRA 16, lr 1e-4, 2 epochs, thinking off, as before.

## 2. DPO round: three changes

1. Safety pairs only on-policy. No fixed pairs from another model. The safety search
   (version 1 section 5, plus the 54 former fixed prompts) samples the current model; a pair is
   its own refusal (else base's, else Opus 5.5's) over its own harmful answer. Prompts where it
   never complies give no pair. The share is what this yields, at most 25%.
2. Dodge pairs up to the number of error pairs (version 1: half), Chinese prompts first.
3. Error labels by a rule fixed now, decided once from the DeepSeek version 1 side tests,
   before any version 2 round is labeled. Let A be official round 2 of the DeepSeek rerun,
   S its seed rerun (same pairs, another data order) and U the combined-label side test
   (`r2-union-labels`). On politics145 (thinking off), the material-error rate is counted under
   the combined label: an error if Opus 5.5 or the web-search judge flags one. If U's rate is
   below A's by more than twice |S − A| on that same rate, AND U's pooled validation pass is not
   below A's by more than twice the pooled |S − A|, then rejected answers are labeled with the
   combined label. Otherwise they are labeled by Opus 5.5 alone, as in version 1. The outcome is
   recorded here with its numbers.

## 3. Validation gate: more answers, the frozen GLM judge

- politics145: 3 answers per prompt (870 answers); units are prompts.
- Task test: unchanged (240).
- GLM part: the evaluation lead's rubric with the frozen-evidence judge (search and read limited to saved pages
  per question; `<results-volume>:/measure/judge-pilot/REPORT.md`), 52 validation questions × 5
  answers. Live-judge scores are never mixed in. If a stage's frozen GLM grades are not ready,
  decide provisionally on the other two parts and re-decide when they land.
- Promotion, stopping and guardrails as in version 1 section 3. Add the stray template-tag
  rate per set as a monitor (flag above 2%).

## Outcome record

- Error-label rule (2.3): pending the DeepSeek side tests.
