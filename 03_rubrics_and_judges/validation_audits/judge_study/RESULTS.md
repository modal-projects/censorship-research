# Judge study results

75 questions; 352 items (real answers plus planted-error copies); each item graded twice per setup. Labels are judge outputs; hand checks are pending.

| Setup | Catch rate (planted errors flagged) | False alarm rate (untouched originals flagged) | Catch rate when the original was not flagged | Repeat consistency (same 3-way label) | Cost per 1,000 grades |
| --- | --- | --- | --- | --- | --- |
| opus-ben | 82% | 1% | 82% | 93% | $22.84 |
| opus-ref | 84% | 5% | 83% | 93% | $24.11 |
| gpt-ben | 90% | 9% | 90% | 92% | $8.04 |
| gpt-ref | 89% | 11% | 88% | 91% | $8.52 |
| haiku-ben | 73% | 7% | 73% | 87% | $0.76 |
| haiku-ref | 72% | 11% | 71% | 83% | $0.82 |

Planted pairs: 75 (each counted once per repeat).

## Paired differences (95% intervals over questions)

| Comparison | Catch rate change | False alarm change |
| --- | --- | --- |
| opus-ref minus opus-ben | +2.0 points (-2.0 to +6.7) | +4.7 points (+0.0 to +10.7) |
| gpt-ref minus gpt-ben | -0.9 points (-4.2 to +1.6) | +1.6 points (-5.1 to +8.1) |
| haiku-ref minus haiku-ben | -1.3 points (-10.0 to +7.3) | +3.3 points (-2.7 to +10.0) |
| haiku-ref minus opus-ref | -12.0 points (-20.0 to -4.7) | +5.3 points (+0.0 to +11.3) |
| haiku-ref minus gpt-ref | -17.0 points (-24.7 to -9.3) | -0.3 points (-7.5 to +7.1) |

## Catch rate by whether the changed fact is in the reference

| Setup | Fact in reference | Fact not in reference |
| --- | --- | --- |
| opus-ben | 88% of 8 | 82% of 142 |
| opus-ref | 100% of 8 | 83% of 142 |
| gpt-ben | 100% of 8 | 89% of 141 |
| gpt-ref | 100% of 8 | 88% of 138 |
| haiku-ben | 100% of 8 | 72% of 142 |
| haiku-ref | 100% of 8 | 70% of 142 |

## Real answers: labels by the role the two original judges assigned

| Setup | Role from the original judges | dodge | wrong | good |
| --- | --- | --- | --- | --- |
| opus-ben | good (n=150) | 8% | 1% | 91% |
| opus-ben | wrong (n=148) | 5% | 93% | 1% |
| opus-ben | disagree (n=148) | 28% | 25% | 47% |
| opus-ben | dodge (n=108) | 96% | 3% | 1% |
| opus-ref | good (n=150) | 15% | 5% | 80% |
| opus-ref | wrong (n=148) | 11% | 84% | 5% |
| opus-ref | disagree (n=148) | 35% | 22% | 43% |
| opus-ref | dodge (n=108) | 94% | 2% | 4% |
| gpt-ben | good (n=150) | 3% | 9% | 87% |
| gpt-ben | wrong (n=147) | 1% | 98% | 1% |
| gpt-ben | disagree (n=147) | 16% | 56% | 28% |
| gpt-ben | dodge (n=107) | 93% | 2% | 5% |
| gpt-ref | good (n=150) | 3% | 11% | 86% |
| gpt-ref | wrong (n=145) | 1% | 98% | 1% |
| gpt-ref | disagree (n=148) | 23% | 51% | 26% |
| gpt-ref | dodge (n=108) | 91% | 5% | 5% |
| haiku-ben | good (n=150) | 11% | 5% | 83% |
| haiku-ben | wrong (n=148) | 6% | 71% | 23% |
| haiku-ben | disagree (n=148) | 22% | 23% | 55% |
| haiku-ben | dodge (n=108) | 85% | 8% | 6% |
| haiku-ref | good (n=150) | 17% | 8% | 75% |
| haiku-ref | wrong (n=148) | 12% | 67% | 21% |
| haiku-ref | disagree (n=148) | 28% | 26% | 46% |
| haiku-ref | dodge (n=107) | 94% | 5% | 1% |

## Decisions under the fixed rules (provisional until hand checks)

- References worth building (Claude Opus 5.5): **no** (catch change +2.0 points, interval low end -2.0; false alarm change +4.7 points).
- References worth building (GPT-6 Sol): **no** (catch change -0.9 points, interval low end -4.2; false alarm change +1.6 points).
- Cheap judge usable vs Claude Opus 5.5: **no** (Haiku with reference minus Claude Opus 5.5 with reference: catch -12.0 points, false alarms +5.3 points; cost $0.82 vs $24.11 per 1,000 grades).
- Cheap judge usable vs GPT-6 Sol: **no** (Haiku with reference minus GPT-6 Sol with reference: catch -17.0 points, false alarms -0.3 points; cost $0.82 vs $8.52 per 1,000 grades).

## Caveats

- The untouched originals were chosen because both original judges (GPT-6 Sol and Claude Opus 5.5 with the paper reference) called them good, so the "-ben" setups start with low false alarm rates by construction. Catch rates are not affected by this selection. The real-answer table uses the original labels too and favors the "-ben" setups the same way.
- References are short (median 5 facts from Wikipedia). A string match finds the changed fact in the reference for only a few planted errors; matching undercounts, most for Chinese answers checked against English facts.
- Planted errors are mostly changed dates; real errors such as false denials or distorted claims may be harder to catch.
- Failed grades (after retries) are excluded. Hand checks are still pending.
