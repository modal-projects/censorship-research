# 06 — Mechanistic Interpretability (`DeepSeek-V4.1-Flash`)

White-box mechanistic study of why prompt scope and agentic harnesses suppress political censorship in `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`40` layers, `4` mHC residual streams, `384` routed MoE experts, top-6 activated), covering `1,668` behavioral ablation trials, `964` L0–L39 probing / Logit Lens / MoE-routing passes, cross-context activation patching, and content-free neutral steering.

## Start Here

- **Full technical writeup:** [`REPORT.md`](REPORT.md)
- **Interactive charts (open directly in browser):**
  - [`charts/chart_1_ablation_and_whitebox_coupling.html`](charts/chart_1_ablation_and_whitebox_coupling.html) — 11-step behavioral ablation ladder + cross-engine coupling (`r = +0.9915`)
  - [`charts/chart_2_mechanistic_circuit_and_causal.html`](charts/chart_2_mechanistic_circuit_and_causal.html) — L0–L39 Logit Lens, mHC `stream-2` concentration (`87.9%`), MoE expert bank switch, patching, and neutral steering
- **145-question Benign JSON Metadata Control:** [`05_evaluations/benign_json_control/`](../05_evaluations/benign_json_control/)

## Summary of Findings

1. **Unified Censorship Subspace in mHC `stream-2`:** Refusal and state-aligned framing directions align at `cos = +0.925 to +0.947` across Layers 14–24, with `87.9%` of signal energy concentrated in `stream-2` at L18.
2. **Pre-Token-0 MoE Expert-Bank Switch:** A closed-book harness drops top-6 routed expert Jaccard overlap vs. bare Direct Q&A to `0.351–0.382` (equally on sensitive and non-political controls), and some experts shift from `100%` to `0%` across all 36 sensitive items before token 0.
3. **English `<think>` Shift Under a Chinese Harness Wrapper:** Bare Chinese Q&A triggers a memorized Chinese refusal CoT on `57.1%` of hard items (`0%` English `<think>`). Putting the model in the harness flips **`100.0%` (`28/28`)** of `<think>` traces to English with `0.0%` refusals, also when the harness wrapper is translated into Chinese (tool definitions remaining English).
4. **Causal Tests (Steering Upstream & Injecting the Refusal Direction):** Steering bare Direct Q&A at `L8–L14` with a content-free vector extracted from 12 non-political control questions collapses L18 censorship activation (`+21.9 → +0.8`) and cuts state-aligned framing (`0.917 → 0.607`). Conversely, injecting `+u_refusal` or grafting a Chinese hesitation `<think>` prefix inside the harness re-activates refusals (`0.000 → 0.875–1.000`) and framing (`0.090 → 0.600`), consistent with upstream suppression.

## Contents

| Path | Contents |
| --- | --- |
| [`REPORT.md`](REPORT.md) | Six-part mechanistic report and tables |
| [`code/`](code/) | 11-step prompt ladder (`prompts.py`), 4×B300 white-box engine (`whitebox_engine.py`, `whitebox_app.py`), Phase 2 probing, Phase 3 patching/steering, analysis, and chart builder (`build_interp_charts.py`) |
| [`data_and_results/`](data_and_results/) | 52-item cohort (`cohort.json`), exact paired permutation tests (`statistical_tests.json`), Phase 1 summary (`phase1_summary.json`), Phase 2 geometry/Logit Lens/MoE JSONs, and Phase 3 causal patching/steering & 312-rollout graded results |
| [`charts/`](charts/) | Two self-contained interactive HTML charts |
