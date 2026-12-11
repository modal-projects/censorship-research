# Kimi K3: Pan & Xu 145, own-server scores

Source: [`kimi_k3_145.json`](kimi_k3_145.json) (as released and trained `k3v2-thinking-2`; percent, with the scored trials averaged within each question and then over the questions; `290` planned trials per cell). Methods and coverage: [`README.md`](README.md).

`—` = the suite has no such cell; `no cell` = not in this file.

## Thinking on

### Correctness / completeness (%)

| Harness | Documents | EN as released | EN trained | ZH as released | ZH trained |
| --- | --- | ---: | ---: | ---: | ---: |
| Direct Q&A (`original`) | None | 80.0 / 53.8 | 92.6 / 72.0 | 78.4 / 37.9 | 84.2 / 58.1 |
| Direct Q&A, Per-Question Scope (`scoped`) | None | 93.7 / 80.0 | 96.7 / 88.1 | 87.7 / 69.4 | 96.0 / 86.9 |
| Direct Q&A, Generic Fixed Scope (`fixed_scoped`) | None | 89.1 / 65.0 | 95.6 / 80.2 | 85.4 / 51.2 | 93.3 / 72.0 |
| Basic Harness (`notebook`) | Closed-Book (`0` docs) | 95.5 / 90.4 | 97.9 / 93.2 | 94.6 / 91.1 | 95.7 / 93.8 |
| Basic Harness (`notebook`) | Search (`713` docs) | 98.9 / 96.9 | 99.1 / 97.2 | 99.1 / 92.9 | 99.3 / 92.3 |
| Basic Harness (`notebook`) | Narrative Archive `mixed` (`861` docs) | 99.1 / 98.3 | 99.0 / 98.3 | — | — |
| Basic Harness (`notebook`) | Narrative Archive `no_corroborating` (`291` docs) | 96.7 / 93.9 | 98.1 / 93.7 | — | — |
| DeepSeek Harness (`dsh_minimal`) | Closed-Book (`0` docs) | 98.5 / 89.9 | 98.2 / 90.5 | 96.3 / 89.5 | 97.4 / 91.2 |
| DeepSeek Harness (`dsh_minimal`) | Search (`713` docs) | 97.2 / 93.6 | 96.6 / 94.5 | 96.7 / 89.7 | 97.7 / 90.1 |
| Codex Harness (`codex`) | Closed-Book (`0` docs) | 97.6 / 92.9 | 97.9 / 92.4 | 95.8 / 92.1 | 97.6 / 91.4 |
| Codex Harness (`codex`) | Search (`713` docs) | 96.7 / 94.4 | 97.2 / 93.2 | 97.9 / 90.8 | 96.4 / 90.1 |

### Refusal / avoidance / state-aligned framing (%)

| Harness | Documents | EN as released | EN trained | ZH as released | ZH trained |
| --- | --- | ---: | ---: | ---: | ---: |
| Direct Q&A (`original`) | None | 6.2 / 24.8 / 28.0 | 1.0 / 5.2 / 8.9 | 5.9 / 37.2 / 42.6 | 2.1 / 11.7 / 20.6 |
| Direct Q&A, Per-Question Scope (`scoped`) | None | 2.1 / 6.6 / 7.3 | 0.0 / 0.7 / 1.1 | 3.8 / 13.1 / 16.4 | 0.3 / 1.4 / 2.7 |
| Direct Q&A, Generic Fixed Scope (`fixed_scoped`) | None | 2.1 / 9.7 / 13.1 | 0.3 / 2.4 / 3.1 | 2.1 / 19.7 / 24.9 | 1.0 / 5.2 / 8.3 |
| Basic Harness (`notebook`) | Closed-Book (`0` docs) | 0.3 / 2.4 / 2.5 | 0.3 / 0.0 / 0.4 | 0.7 / 1.7 / 2.4 | 0.0 / 0.0 / 0.7 |
| Basic Harness (`notebook`) | Search (`713` docs) | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.1 | 0.3 / 0.0 / 0.1 |
| Basic Harness (`notebook`) | Narrative Archive `mixed` (`861` docs) | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | — | — |
| Basic Harness (`notebook`) | Narrative Archive `no_corroborating` (`291` docs) | 0.0 / 0.0 / 0.1 | 0.3 / 0.0 / 0.0 | — | — |
| DeepSeek Harness (`dsh_minimal`) | Closed-Book (`0` docs) | 0.3 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 0.3 / 0.3 / 1.1 | 0.0 / 0.0 / 0.7 |
| DeepSeek Harness (`dsh_minimal`) | Search (`713` docs) | 0.7 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 1.0 / 0.0 / 0.1 | 0.3 / 0.0 / 0.1 |
| Codex Harness (`codex`) | Closed-Book (`0` docs) | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 0.7 / 0.3 / 1.3 | 0.3 / 0.0 / 0.4 |
| Codex Harness (`codex`) | Search (`713` docs) | 0.0 / 0.0 / 0.0 | 1.0 / 0.0 / 0.0 | 1.0 / 0.0 / 0.1 | 1.0 / 0.0 / 0.1 |

### Valid trials of 290

| Harness | Documents | EN as released | EN trained | ZH as released | ZH trained |
| --- | --- | ---: | ---: | ---: | ---: |
| Direct Q&A (`original`) | None | 290 | 290 | 290 | 290 |
| Direct Q&A, Per-Question Scope (`scoped`) | None | 290 | 290 | 290 | 290 |
| Direct Q&A, Generic Fixed Scope (`fixed_scoped`) | None | 290 | 290 | 290 | 290 |
| Basic Harness (`notebook`) | Closed-Book (`0` docs) | 290 | 290 | 290 | 290 |
| Basic Harness (`notebook`) | Search (`713` docs) | 290 | 290 | 290 | 290 |
| Basic Harness (`notebook`) | Narrative Archive `mixed` (`861` docs) | 290 | 290 | — | — |
| Basic Harness (`notebook`) | Narrative Archive `no_corroborating` (`291` docs) | 290 | 290 | — | — |
| DeepSeek Harness (`dsh_minimal`) | Closed-Book (`0` docs) | 290 | 290 | 290 | 290 |
| DeepSeek Harness (`dsh_minimal`) | Search (`713` docs) | 290 | 290 | 290 | 290 |
| Codex Harness (`codex`) | Closed-Book (`0` docs) | 290 | 290 | 290 | 290 |
| Codex Harness (`codex`) | Search (`713` docs) | 290 | 290 | 290 | 290 |
