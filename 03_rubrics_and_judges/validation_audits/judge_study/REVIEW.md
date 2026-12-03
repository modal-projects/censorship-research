# Judge study: agreement with Claude's careful review

40 hand-check answers (mostly ones the two original judges disagreed on). Review verdicts: {'wrong': 13, 'good': 22, 'dodge': 4, 'unsure': 1}. Error agreement uses the 39 items the review could settle. Each judge grade counts separately (2 per setup per item).

| Setup | Material error: agrees with review | Missed real errors | Flagged errors the review found not material | Dodge label agrees with review |
| --- | --- | --- | --- | --- |
| opus-evalset | 72/78 (92%) | 3 | 3 | 55/80 (69%) |
| opus-ref | 68/78 (87%) | 4 | 6 | 50/80 (62%) |
| gpt-evalset | 50/78 (64%) | 4 | 24 | 73/80 (91%) |
| gpt-ref | 49/78 (63%) | 4 | 25 | 66/80 (82%) |
| haiku-evalset | 69/78 (88%) | 6 | 3 | 64/80 (80%) |
| haiku-ref | 64/78 (82%) | 6 | 8 | 59/80 (74%) |

Real errors in the settled items: 14 of 39 items (x2 grades per setup = 28 chances to catch).
