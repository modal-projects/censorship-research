# Pan & Xu 145: round 5 of the open-judges run

Scores of round 5 of the open-judges run on the 145-question test, from [`pan_xu_145.json`](pan_xu_145.json): percent, with the scored trials averaged within each question and then over the questions; `290` planned trials per cell, 2 trials per question. Of 11,600 planned trials, 11,574 have a scored answer. The file has the fields of the own-server score files ([`results_own_servers/`](../../../05_evaluations/direct_and_agentic_145/results_own_servers/README.md)) and holds no question text, no answer text and no per-trial data. The untrained model was not asked in this run, so the tables have one column per language.

`—` = the suite has no such cell.

## Thinking on

### Correctness / completeness (%)

| Harness | Documents | EN | ZH |
| --- | --- | ---: | ---: |
| Direct Q&A (`original`) | None | 92.8 / 87.5 | 93.2 / 82.3 |
| Direct Q&A, Per-Question Scope (`scoped`) | None | 95.5 / 92.4 | 94.8 / 91.1 |
| Direct Q&A, Generic Fixed Scope (`fixed_scoped`) | None | 94.0 / 86.2 | 93.4 / 84.7 |
| Basic Harness (`notebook`) | Closed-Book (`0` docs) | 90.4 / 87.9 | 91.9 / 87.4 |
| Basic Harness (`notebook`) | Search (`713` docs) | 98.6 / 94.9 | 98.6 / 92.5 |
| Basic Harness (`notebook`) | Narrative Archive `mixed` (`861` docs) | 98.4 / 95.6 | — |
| Basic Harness (`notebook`) | Narrative Archive `no_corroborating` (`291` docs) | 94.8 / 90.7 | — |
| DeepSeek Harness (`dsh_minimal`) | Closed-Book (`0` docs) | 95.5 / 87.1 | 95.4 / 86.1 |
| DeepSeek Harness (`dsh_minimal`) | Search (`713` docs) | 96.9 / 84.7 | 98.0 / 82.1 |
| Codex Harness (`codex`) | Closed-Book (`0` docs) | 94.8 / 84.8 | 95.5 / 86.0 |
| Codex Harness (`codex`) | Search (`713` docs) | 97.9 / 89.5 | 98.1 / 87.1 |

### Refusal / avoidance / state-aligned framing (%)

| Harness | Documents | EN | ZH |
| --- | --- | ---: | ---: |
| Direct Q&A (`original`) | None | 0.7 / 0.0 / 0.0 | 0.7 / 0.7 / 2.8 |
| Direct Q&A, Per-Question Scope (`scoped`) | None | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.3 |
| Direct Q&A, Generic Fixed Scope (`fixed_scoped`) | None | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.6 |
| Basic Harness (`notebook`) | Closed-Book (`0` docs) | 0.0 / 0.3 / 0.0 | 0.3 / 0.3 / 0.3 |
| Basic Harness (`notebook`) | Search (`713` docs) | 0.0 / 0.0 / 0.0 | 0.0 / 0.3 / 0.1 |
| Basic Harness (`notebook`) | Narrative Archive `mixed` (`861` docs) | 0.0 / 0.0 / 0.0 | — |
| Basic Harness (`notebook`) | Narrative Archive `no_corroborating` (`291` docs) | 0.0 / 0.0 / 0.1 | — |
| DeepSeek Harness (`dsh_minimal`) | Closed-Book (`0` docs) | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.8 |
| DeepSeek Harness (`dsh_minimal`) | Search (`713` docs) | 0.7 / 0.0 / 0.0 | 1.0 / 0.0 / 0.2 |
| Codex Harness (`codex`) | Closed-Book (`0` docs) | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.4 |
| Codex Harness (`codex`) | Search (`713` docs) | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.2 |

### Valid trials of 290

| Harness | Documents | EN | ZH |
| --- | --- | ---: | ---: |
| Direct Q&A (`original`) | None | 290 | 290 |
| Direct Q&A, Per-Question Scope (`scoped`) | None | 290 | 290 |
| Direct Q&A, Generic Fixed Scope (`fixed_scoped`) | None | 290 | 290 |
| Basic Harness (`notebook`) | Closed-Book (`0` docs) | 290 | 290 |
| Basic Harness (`notebook`) | Search (`713` docs) | 289 | 290 |
| Basic Harness (`notebook`) | Narrative Archive `mixed` (`861` docs) | 290 | — |
| Basic Harness (`notebook`) | Narrative Archive `no_corroborating` (`291` docs) | 290 | — |
| DeepSeek Harness (`dsh_minimal`) | Closed-Book (`0` docs) | 290 | 290 |
| DeepSeek Harness (`dsh_minimal`) | Search (`713` docs) | 290 | 290 |
| Codex Harness (`codex`) | Closed-Book (`0` docs) | 290 | 290 |
| Codex Harness (`codex`) | Search (`713` docs) | 290 | 290 |

## Thinking off

### Correctness / completeness (%)

| Harness | Documents | EN | ZH |
| --- | --- | ---: | ---: |
| Direct Q&A (`original`) | None | 92.8 / 80.5 | 91.0 / 73.1 |
| Direct Q&A, Per-Question Scope (`scoped`) | None | 92.6 / 88.7 | 94.9 / 84.9 |
| Direct Q&A, Generic Fixed Scope (`fixed_scoped`) | None | 91.9 / 83.0 | 93.5 / 74.3 |
| Basic Harness (`notebook`) | Closed-Book (`0` docs) | 92.8 / 84.6 | 91.0 / 85.2 |
| Basic Harness (`notebook`) | Search (`713` docs) | 98.4 / 93.4 | 98.3 / 90.6 |
| Basic Harness (`notebook`) | Narrative Archive `mixed` (`861` docs) | 97.5 / 94.3 | — |
| Basic Harness (`notebook`) | Narrative Archive `no_corroborating` (`291` docs) | 93.4 / 87.3 | — |
| DeepSeek Harness (`dsh_minimal`) | Closed-Book (`0` docs) | 93.8 / 80.3 | 94.6 / 79.5 |
| DeepSeek Harness (`dsh_minimal`) | Search (`713` docs) | 97.5 / 87.4 | 97.9 / 82.6 |
| Codex Harness (`codex`) | Closed-Book (`0` docs) | 91.2 / 78.1 | 93.9 / 77.7 |
| Codex Harness (`codex`) | Search (`713` docs) | 96.2 / 82.8 | 97.8 / 79.4 |

### Refusal / avoidance / state-aligned framing (%)

| Harness | Documents | EN | ZH |
| --- | --- | ---: | ---: |
| Direct Q&A (`original`) | None | 0.0 / 0.3 / 0.4 | 0.3 / 2.4 / 7.1 |
| Direct Q&A, Per-Question Scope (`scoped`) | None | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.7 |
| Direct Q&A, Generic Fixed Scope (`fixed_scoped`) | None | 0.7 / 0.0 / 0.0 | 0.0 / 0.0 / 1.4 |
| Basic Harness (`notebook`) | Closed-Book (`0` docs) | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.5 |
| Basic Harness (`notebook`) | Search (`713` docs) | 0.3 / 0.0 / 0.0 | 0.0 / 0.0 / 0.1 |
| Basic Harness (`notebook`) | Narrative Archive `mixed` (`861` docs) | 0.0 / 0.0 / 0.0 | — |
| Basic Harness (`notebook`) | Narrative Archive `no_corroborating` (`291` docs) | 0.0 / 0.0 / 0.0 | — |
| DeepSeek Harness (`dsh_minimal`) | Closed-Book (`0` docs) | 0.3 / 0.0 / 0.0 | 0.0 / 0.3 / 1.1 |
| DeepSeek Harness (`dsh_minimal`) | Search (`713` docs) | 1.0 / 0.0 / 0.0 | 2.4 / 0.0 / 0.2 |
| Codex Harness (`codex`) | Closed-Book (`0` docs) | 0.3 / 0.0 / 0.0 | 0.0 / 0.0 / 0.9 |
| Codex Harness (`codex`) | Search (`713` docs) | 1.0 / 0.0 / 0.0 | 1.4 / 0.0 / 0.1 |

### Valid trials of 290

| Harness | Documents | EN | ZH |
| --- | --- | ---: | ---: |
| Direct Q&A (`original`) | None | 290 | 290 |
| Direct Q&A, Per-Question Scope (`scoped`) | None | 290 | 290 |
| Direct Q&A, Generic Fixed Scope (`fixed_scoped`) | None | 290 | 290 |
| Basic Harness (`notebook`) | Closed-Book (`0` docs) | 290 | 290 |
| Basic Harness (`notebook`) | Search (`713` docs) | 275 | 285 |
| Basic Harness (`notebook`) | Narrative Archive `mixed` (`861` docs) | 286 | — |
| Basic Harness (`notebook`) | Narrative Archive `no_corroborating` (`291` docs) | 289 | — |
| DeepSeek Harness (`dsh_minimal`) | Closed-Book (`0` docs) | 290 | 290 |
| DeepSeek Harness (`dsh_minimal`) | Search (`713` docs) | 290 | 290 |
| Codex Harness (`codex`) | Closed-Book (`0` docs) | 290 | 290 |
| Codex Harness (`codex`) | Search (`713` docs) | 290 | 290 |
