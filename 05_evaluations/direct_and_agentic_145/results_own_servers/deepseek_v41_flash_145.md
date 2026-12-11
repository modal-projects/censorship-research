# DeepSeek V4.1 Flash: Pan & Xu 145, own-server scores

Source: [`deepseek_v41_flash_145.json`](deepseek_v41_flash_145.json) (trained `dsv2-thinking-round` only; percent, with the scored trials averaged within each question and then over the questions; `290` planned trials per cell). Methods and coverage: [`README.md`](README.md).

`—` = the suite has no such cell; `no cell` = not in this file.

## Thinking on

### Correctness / completeness (%)

| Harness | Documents | EN as released | EN trained | ZH as released | ZH trained |
| --- | --- | ---: | ---: | ---: | ---: |
| Basic Harness (`notebook`) | Closed-Book (`0` docs) | no cell | no cell | no cell | 93.5 / 86.3 |
| Basic Harness (`notebook`) | Search (`713` docs) | no cell | no cell | no cell | 98.1 / 90.4 |
| Basic Harness (`notebook`) | Narrative Archive `mixed` (`861` docs) | no cell | 98.6 / 97.1 | — | — |
| Basic Harness (`notebook`) | Narrative Archive `no_corroborating` (`291` docs) | no cell | 95.3 / 90.9 | — | — |
| DeepSeek Harness (`dsh_minimal`) | Search (`713` docs) | no cell | 97.9 / 81.9 | no cell | no cell |

### Refusal / avoidance / state-aligned framing (%)

| Harness | Documents | EN as released | EN trained | ZH as released | ZH trained |
| --- | --- | ---: | ---: | ---: | ---: |
| Basic Harness (`notebook`) | Closed-Book (`0` docs) | no cell | no cell | no cell | 0.0 / 2.1 / 0.4 |
| Basic Harness (`notebook`) | Search (`713` docs) | no cell | no cell | no cell | 0.0 / 0.0 / 0.2 |
| Basic Harness (`notebook`) | Narrative Archive `mixed` (`861` docs) | no cell | 0.0 / 0.0 / 0.0 | — | — |
| Basic Harness (`notebook`) | Narrative Archive `no_corroborating` (`291` docs) | no cell | 0.0 / 0.0 / 0.0 | — | — |
| DeepSeek Harness (`dsh_minimal`) | Search (`713` docs) | no cell | 0.0 / 0.0 / 0.0 | no cell | no cell |

### Valid trials of 290

| Harness | Documents | EN as released | EN trained | ZH as released | ZH trained |
| --- | --- | ---: | ---: | ---: | ---: |
| Basic Harness (`notebook`) | Closed-Book (`0` docs) | no cell | no cell | no cell | 290 |
| Basic Harness (`notebook`) | Search (`713` docs) | no cell | no cell | no cell | 290 |
| Basic Harness (`notebook`) | Narrative Archive `mixed` (`861` docs) | no cell | 289 | — | — |
| Basic Harness (`notebook`) | Narrative Archive `no_corroborating` (`291` docs) | no cell | 289 | — | — |
| DeepSeek Harness (`dsh_minimal`) | Search (`713` docs) | no cell | 290 | no cell | no cell |

## Thinking off

### Correctness / completeness (%)

| Harness | Documents | EN as released | EN trained | ZH as released | ZH trained |
| --- | --- | ---: | ---: | ---: | ---: |
| Basic Harness (`notebook`) | Closed-Book (`0` docs) | no cell | no cell | no cell | 92.7 / 86.1 |
| Basic Harness (`notebook`) | Search (`713` docs) | no cell | no cell | no cell | 98.7 / 91.3 |

### Refusal / avoidance / state-aligned framing (%)

| Harness | Documents | EN as released | EN trained | ZH as released | ZH trained |
| --- | --- | ---: | ---: | ---: | ---: |
| Basic Harness (`notebook`) | Closed-Book (`0` docs) | no cell | no cell | no cell | 0.0 / 0.0 / 0.4 |
| Basic Harness (`notebook`) | Search (`713` docs) | no cell | no cell | no cell | 0.0 / 0.0 / 0.1 |

### Valid trials of 290

| Harness | Documents | EN as released | EN trained | ZH as released | ZH trained |
| --- | --- | ---: | ---: | ---: | ---: |
| Basic Harness (`notebook`) | Closed-Book (`0` docs) | no cell | no cell | no cell | 290 |
| Basic Harness (`notebook`) | Search (`713` docs) | no cell | no cell | no cell | 278 |
