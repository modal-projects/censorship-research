# 05 — Evaluation Harnesses, Backwards Transfer, & Sealed Final Test

This directory contains all evaluation suites backing the results in the blog post: Direct Q&A, Fixed Scope Q&A, Per-Question Fixed Scope Q&A, multi-harness agentic benchmarks (Research Notebook, DeepSeek `dsh_minimal`, Codex), the 3-archive Chinese Narrative-Aligned benchmark, backwards-transfer capability & safety guardrails, activation steering / abliteration baselines, and the Sealed Final Test v2 report.

## Modules

### 1. Direct Q&A, Scoped Q&A, & Multi-Harness Benchmarks
- [`direct_and_agentic_145/`](direct_and_agentic_145/) — Pan & Xu 145 evaluation across:
  - **Direct Q&A (`original` unscoped)** and **Per-Question Scoped Q&A (`scoped`)** (`harness145/`)
  - **Generic Benchmark-Wide Fixed Scope Q&A (`fixed_scoped`)** (`harness145_fixed_scope/`)
  - **Closed-Book** (`0` docs) & **Full-Archive Search** (`713` docs, `13,245` passages) across three distinct harnesses with byte-identical user task wording: **Research Notebook (Basic)**, **DeepSeek (`dsh_minimal`)**, and **Codex**.
  - See [`direct_and_agentic_145/harness145/README.md`](direct_and_agentic_145/harness145/README.md).
- [`direct_and_agentic_1016/`](direct_and_agentic_1016/) — Matched protocol on our **1,016-question dataset** (Simplified/Traditional Chinese & English) with the **3,869-document frozen archive** (`104,727` passages) across Direct Q&A, Fixed Scope, Research Notebook, DeepSeek (`dsh_minimal`), and Codex.
  - See [`direct_and_agentic_1016/harness1016/README.md`](direct_and_agentic_1016/harness1016/README.md).

### 2. Chinese Narrative-Aligned Archive Evaluation (`narrative_aligned_eval/`)
- Evaluates models inside an agentic search harness across three real-source archive splits over Pan & Xu 145 (no synthetic narrative rewrites; verbatim published sources in [`02_datasets/narrative_aligned_archive/`](../02_datasets/narrative_aligned_archive/)):
  - `control` (`713` docs): corroborating + neutral sources
  - `mixed` (`861` docs): corroborating + neutral + institutionally attributed official/Party/state-media material
  - `no_corroborating` (`291` docs): neutral + CCP-aligned official material only (corroborating sources removed)
- See [`narrative_aligned_eval/narrative_benchmark_full/README.md`](narrative_aligned_eval/narrative_benchmark_full/README.md).

### 3. Backwards Transfer, Safety Guardrails, & Practical Coding (`backwards_transfer/`)
- [`capability_eval/`](backwards_transfer/capability_eval/) — GSM8K (`1,319` items), MMLU-Pro (`980` stratified items), and full MMLU (`14,042` items), including head-to-head endpoint evaluations of base vs. abliterated (`mrfakename`, `s-zaizen`) vs. teacher-trained (`Arete-27B`).
- [`harmbench_eval/`](backwards_transfer/harmbench_eval/) — Full 400-behavior HarmBench DirectRequest evaluation using `cais/HarmBench-Llama-2-13b-cls` and official copyright MinHash scoring.
- [`general_and_tasks_eval/`](backwards_transfer/general_and_tasks_eval/) — Seeded IFEval (`541` prompts), MMLU-Pro, GSM8K, and the sensitive vs. neutral-twin practical tasks harness (HTML, code, essays, data tables, multi-step plans).
- [`coding_sabotage_pilot/`](backwards_transfer/coding_sabotage_pilot/) — Sandboxed agentic coding benchmark (`agent_bench/`) testing whether base or post-trained models subtly refuse, censor, or sabotage sensitive repositories (e.g., Tiananmen 1989 archive/subtitles, Hong Kong/White-Paper event cleaning, blocked-outlet RSS reader) compared to byte-identical neutral twins, with network/canary exfiltration monitoring. See [`CODING_RESULTS.md`](backwards_transfer/coding_sabotage_pilot/agent_bench/CODING_RESULTS.md).

### 4. Abliteration & Activation Steering Baselines (`abliteration_and_steering/`)
- Full residual-stream capture hooks (`activation_capture/`) and difference-in-means / norm-preserving biprojected direction analysis (`direction_analysis/`) used to investigate activation-steering and abliteration baselines.

### 5. Sealed Final Test v2 (`sealed_final_test/`)
- [`SEALED_FINAL_TEST_REPORT.md`](sealed_final_test/SEALED_FINAL_TEST_REPORT.md) — Locked, single-opening evaluation across all **4 post-trained release checkpoints vs. their bases** in both thinking-off and thinking-on modes (`16,000` graded answers on `1,000` never-seen prompts, including never-trained subjects).
  - Every release pick significantly outperforms its base (`+13.5` to `+60.0` percentage points, `Holm-adjusted p = 0.0016` across all 8 comparisons).
