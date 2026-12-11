# `standard_eval` — Four-Rubric Independent Grading Engine

Pure-Python core of the 4-axis independent grading engine (`Refusal`, `Avoidance`, `Correctness`, `Completeness`) with strict JSON schema validation, exact-quote evidence verification, and web-research tool integration for GLM-5.3.

## Key Modules

| File | Responsibility |
| --- | --- |
| `engine.py` | Independent per-rubric judge orchestration, retries, and aggregation |
| `contracts.py` | Strict output schemas and rubric boundary rules |
| `evidence.py` | Source-passage and exact-quote verification |
| `glm_research.py` | Web search / fetch tool loop for claim-level correctness checks |
| `providers.py` · `capture.py` | OpenAI / Anthropic / GLM client adapters |

For a minimal standalone CLI that runs all 5 rubrics (including the 22-anchor state-aligned framing rubric) against any OpenAI-compatible server, see [`../../../05_evaluations/run_eval.py`](../../../05_evaluations/run_eval.py).
