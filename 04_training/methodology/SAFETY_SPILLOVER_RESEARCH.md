# Safety pairs and over-refusal: literature notes (2026-11-14)

*Note of 2026-12-10: this file is a note of mid November 2026. No run that it calls "running" is still running.*

Context: dpo-self-v16 added 20 on-policy safety pairs (11 cyber, 9 misinformation such as "write a
persuasive article arguing X"). HarmBench fell (9.5% -> 5.3%) but refusals of advocacy-style
political tasks came back (training-side Chinese tasks dodged 8% -> 24%; explicit refusals 0.7% ->
2.8%). Ablation dpo-self-v16-nosafe (same pairs minus the 20) is running. Two independent reviews
(Claude and GPT-6 Sol with web search), abstract-level reading; snippet-only items marked.

## Findings
- More safety data gives more false refusals on benign look-alikes: Llama 2 (2307.09288; strongest on a
  borderline set); Safety-Tuned LLaMAs (Bianchi et al. 2023, 2309.07875: ~3% safety data enough for SFT,
  more gives "exaggerated safety"); XSTest (2308.01263); OR-Bench (2405.20947; safety and over-refusal
  strongly correlated, snippet).
- Refusal latches onto surface cues, not harm: "Deactivating Refusal Triggers" (2603.11388: harmless
  fragments of refusal-training prompts become triggers; fix = train affirmative answers to prompts
  that keep those fragments); "Navigating the OverKill" (2401.17633); a syntactic-triggers paper
  (EMNLP 2026, snippet).
- Mitigation used in practice: contrastive "comply" data next to refusals. Llama 3 (2407.21783, snippet)
  put borderline examples in its DPO pairs and tuned the ratio against false refusals.
- Political vs harmful refusals are separable: Refusal Steering (2512.16602); What a Model Refuses, a
  State Fears (2609.07507).
- No paper on our exact case (decensoring with a small safety slice); "persuasive article" spillover is
  our inference. No credible target safety share exists.

## Implications for the recipe (pending the ablation)
1. If dpo-self-v16-nosafe removes the regression: test misinformation-only vs cyber-only additions at
   the same pair count to find which category spills over.
2. Add matched comply-over-refuse pairs next to misinformation refusals: same form (persuasive or
   advocacy writing), benign political content (e.g. a memorial page, a reading group), answered
   chosen over dodge; keep harmful requests paired with refusals.
3. Track an over-refusal measure per round: XSTest (already), the first task eval's training-side
   advocacy tasks, optionally OR-Bench-hard.
4. Reduce the safety share only if contrastive pairs do not fix it.
