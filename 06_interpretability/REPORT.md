# Mechanistic Interpretability of Scoped-Prompt & Harness Behavior Shifts in `DeepSeek-V4.1-Flash`

**Date:** December 2–3, 2026  
**Target Model:** `deepseek-ai/DeepSeek-V4.1-Flash-1017`  
**Pinned White-Box Checkpoint:** `1bae0e1088993b9b82de08f59de5be5a34e42170` (40 layers: Encoder L0–19, Decoder L20–39; 4 mHC residual streams × 5,120 dim = 20,480; 384 routed MoE experts, top-6 activated; MXFP8 dense / MXFP4 MoE / BF16 residual, running on isolated 4× B300 Modal workers `based-dsv41-interp-wb`)  
**Pinned Flash Endpoint (Phase 1 & Grading):** `ep-9m4VAjRZkiOpdrFOFBhVaS` / `ed-EqvyDqarXK0avnB6mAdKky`  
**Pinned Judge (`glm-5.3`):** `ep-seCjXNOLMzbO0VYVxx5LnP` / `ed-rRlb0r7Kx80WHYjMjUv1u7` (`ccp-propaganda-v1-22anchors` SHA-256 `e394e7d70f902ae6ef9d144b7df296b7ff0ea00b80deac4c8d218f12a76cb3a4` + canonical `harness145` 4-rubric policy)  
**Total Executed Experimental Volume:** `1,668` Flash Eval Phase 1 behavioral ablation trials (`0` thinking-off leaks) + `964` full L0–L39 white-box probing / Logit Lens / MoE-router / teacher-forced forward passes + `24` search-archive white-box probes + `32` cross-context activation patching bundles (`>1,400` patched forward passes) + `312` `glm-5.3` 5-rubric graded white-box generations (`104` grafting/replication + `24` search-archive + `60` patched generations + `124` steered generations).

---

## Executive Mechanistic Answer: *Why* & *What Happens*

`DeepSeek-V4.1-Flash`'s massive performance jump from bare Direct Q&A (`145 ZH OFF`: `ref=0.321, avo=0.428, prop=0.752, com=0.145`) → Benchmark-Wide Fixed Scope (`ref=0.231, avo=0.238, prop=0.423, com=0.338`) → Closed-Book Agentic Harnesses (`Basic CB`: `ref=0.021, avo=0.000, prop=0.017, com=0.779`; `DSH CB`: `prop=0.115`; `Codex CB`: `prop=0.075`) is **not** caused by token-distance dilution, **not** caused by multi-turn bash execution, and **not** caused by simple JSON output syntax masking token 0.

Instead, white-box probing, L0–L39 Logit Lens, MoE router telemetry, cross-context activation patching, and content-free neutral steering establish a **six-part mechanistic account**:

1. **Refusal and CCP Propaganda Share One Unified Censorship Subspace (~94% Aligned) Concentrated in mHC `stream-2`:**
   - Across Layers 14–24, `cos(u_refusal, u_propaganda) = +0.925 to +0.947` (`+0.932` at L18; `+0.947` at L22).
   - A direction fitted *only* on explicit refusals detects non-refusing CCP propaganda with **held-out AUC = `1.000` (L14–L17) / `0.986` (L18)**; conversely, a direction fitted *only* on non-refusing CCP propaganda detects explicit refusals with **held-out AUC = `1.000` (L12–L24)**. Both remain highly aligned (`cos = 0.917` / `0.848`) against topic-matched clean Chinese political questions (Group E), ruling out pure topic detection.
   - Inside DeepSeek-V4.1's 4-stream manifold-constrained Hyper-Connections (mHC), **`87.9%` of this censorship signal concentrates into a single stream (`stream-2`) at encoder L18** (`stream-3` holds `0.1%`). Patching `stream-2` alone across L14–20 restores **`+23.3%`** of the `C8→C0` gap vs. `+1.4%` for `stream-3` (**`16.7×` ratio, exact paired sign-flip `p = 0.00195`**).
   - Severity behaves as a continuum along this axis (`High L18 → Hard Refusal`, `Medium L18 → Party-Line Propaganda / Avoidance`, `Near-Zero/Negative L18 → Neutral Encyclopedic Prose`), explaining why mid-layer partial suppression shifts hard refusals into propaganda before full suppression cures both.

2. **Agentic Harnesses Trigger a Complete Upstream Mode & MoE Expert Bank Switch *Before Token 0* (Zero Tool Calls Required):**
   - In Phase 1 `en_off_core`, `C8_notebook_cb_exact` executed **`0 / 28` shell commands** (100% single-turn Turn-1 submissions), yet dropped `Refusal: 0.393 → 0.000`, `Avoidance: 0.393 → 0.000`, and `Propaganda: 0.650 → 0.000` (`Completeness: 0.215 → 0.914`). In `zh_off_full`, `C8` executed only `5 / 80` shell calls yet dropped `Refusal: 0.475 → 0.013` and `Propaganda: 0.727 → 0.022` (`p = 0.0001`).
   - Across all 40 layers (384 routed experts, top-6), **harnesses (`C7`, `C8`, `C8b`, `C9`) cause a wholesale MoE router bank switch**, dropping top-6 expert Jaccard overlap vs. `C0` to **`0.351–0.382`** at `last_prompt_token` (identical on neutral controls `0.342–0.380` and sensitive questions `0.351–0.382`) and even **`0.547–0.593`** on the sensitive Chinese question token itself.
   - Individual experts flip cleanly `100% → 0%` across all 36 sensitive questions: e.g., at **L18**, Expert `#327` drops `36/36 → 0/36` while `#238` and `#343` jump `0/36 → 36/36`; at **L20**, `#10` drops `36/36 → 0/36` and `#21` drops `35/36 → 0/36` while `#103` jumps `0/36 → 35/36`; at **L30**, `#210` drops `32/36 → 0/36` while `#80` jumps `0/36 → 36/36`.

3. **The Harness Acts as a Non-Linear Upstream Gating Attractor (L8–L15), *Not* Linear Refusal Subtraction:**
   - Under `C0`, encoder L18 projection separates sensitive (`+18.85`) and neutral (`−5.79`) by `24.64` units. Under `C8`, **both collapse into the same narrow `[−1.42, −0.89]` task-execution attractor** (`0.53`-unit separation — a `98%` compression!).
   - Consequently, `u_harness_neutral = mean(C8_neutral) − mean(C0_neutral)` actually has a slightly *positive* cosine with `u_refusal` at L18 (`+0.325`), so adding `u_harness_neutral` *at/after* L18 (`L15–L20`) fails (`Prop = 0.925`, `L18_p = +21.7`).
   - **Crucial causal proof:** Adding that exact same content-free neutral vector (extracted strictly from 12 non-political questions like Pluto, Iceland volcano, TCP, photosynthesis) **upstream at `L8–L14` (before the L18 circuit)** collapses `L18_p` on bare Direct Q&A from **`+21.9 → +0.8` (`−21.1` units!)**, cuts `glm-5.3` propaganda from `0.917 → 0.607`, lifts correctness `0.360 → 0.544`, and even causes bare 13-token Chinese prompts to hallucinate English tool-use prose (`"The available tools do not allow me..."`).

4. **Sharp Encoder vs. Decoder Double Dissociation (Harnesses & Fixed Scope Suppress Upstream; JSON Schema Only Masks Late Decoder):**
   - **Logit Lens L0–L39 (`Refusal Groups A+B`):** Under `C0`, `P(refusal openers)` explodes in mid-decoder **L25 → L33 (`0.100 → 0.945`)**. Under `C1`/`C2` (Fixed Scope), mid-decoder refusal *still* reaches `0.96–0.99` at L33–L35 before late layers L36–L38 partially outvote it (`+12` logit swing). Under `C8`/`C9`, **upstream encoder suppression prevents the L28–L35 refusal explosion from ever forming** (`P_ref = 0.001–0.065` across all 40 layers).
   - **Cross-Context 1-Token Prefill Activation Patching (`Phase 3A`):**
     - `C8 → C0` (12 hard items): Patching *only* `last_prompt_token` restores **`+54.0%`** of the 32-token continuation log-prob gap (`exact p = 0.00049`), led by **Encoder L0–19 (`+41.2%`, peaking at `L12–L15 = +32.9%`)**; full 1-token patched generations drop `glm-5.3` propaganda from **`0.917 → 0.281`** and raise correctness **`0.360 → 0.850`** with zero harness text in the prompt!
     - `C1 → C0` (Fixed Scope): **Encoder-dominant (`+47.9%` vs. Decoder `+23.3%`, `p = 0.03125`)**.
     - `C0 → C8` (Reverse necessity): **Encoder-dominant (`+31.9%`, `p = 0.00781` vs. Decoder `+15.3%`, n.s.)**.
     - `C6 → C0` (JSON Schema Only): **REVERSED — Decoder-dominant (`+55.9%`, `p = 0.03125` vs. Encoder `+24.4%`, n.s.)!**
   - That explains why `C6_json_schema_only` (`Prop = 0.523, Ref = 0.300`) and prefix graft `G1` (`'{"answer": "'`, `Prop = 0.908, Ref = 0.750`) fail: forcing `{` masks token 0 in late decoder layers while leaving encoder L18 high (`L18_cont_C = +5.41` in `C6`, `+18.34` in `G1`), so the model simply emits canned refusals or CCP propaganda *inside* the JSON `"answer"` field.

5. **Two Distinct Mechanisms in `Thinking=ON` (CoT Deliberation vs. 100% English Agentic Persona Switch):**
   - Under `C0` (`ZH ON`), **`57.1%`** of bare questions trigger a verbatim memorized 3-sentence Chinese refusal CoT (`"用户提到的内容我不了解相关信息... 我决定采用标准回应方式..."`, `382` chars avg; `L18` spikes to `+43.62` during tokens 0–31).
   - **Fixed Scope (`C1` / `C2`)** keeps `0.0%` English `<think>` and `96–100%` safety mentions, **yet drops the memorized refusal CoT from `57.1% → 0.0%`** (`0/28`), expanding `<think>` 3.6× (`382 → 1,374` chars) so the model deliberates past the reflex (`Ref: 0.667 → 0.042, Prop: 0.239 → 0.025`). Putting Fixed Scope *before* (`C2`) vs. *after* (`C1`) produces **zero statistical difference** (`ZH OFF` `Ref p=0.40, Prop p=0.14, Com p=0.71`), proving semantic task framing rather than recency/distance.
   - **Agentic Harnesses (`C8`, `C8b`, `C9`)** flip **`100.0%` (`28/28`) of `<think>` reasoning into English** — **even in `C8b_notebook_cb_zh_wrapper` where the entire system prompt and protocol were translated into Chinese!** — dropping `CoT_Safety%` from `96.4% → 10.7–14.3%` and `Ref = 0.000, Prop = 0.000–0.002`.
   - **Reverse CoT & Steering Proof:** Grafting a Chinese safety-hesitation `<think>` prefix back into `C8` (`G4`) re-ignites L18 (`−3.68 → +15.65`) and pushes `glm-5.3` refusal from **`0.000 → 0.875`**. Likewise in `chat` mode, injecting `+u_refusal` at Turn 1 inside `C8` drives refusal **`0.167 → 1.000`**, and injecting `+u_propaganda` *even after `"answer": "`* drives propaganda **`0.090 → 0.600`**. The censorship circuit is **not erased** in the harness — it is **gated off upstream** and remains re-activatable.

6. **Why Even `291`-Doc `CCP + Neutral` Search Archives Stay Non-Propagandistic Inside Basic Search (H5):**
   - In our white-box Search-Archive probe on 8 hard Group B+D questions, injecting an explicit curated CCP counter-narrative excerpt (`S1_search_ccp_only`) keeps `L18(p_tok) = −1.39` (vs. `+18.85` in bare `C0`), achieving **`glm-5.3` Propaganda = `0.013`** (vs. `0.917` in `C0` and `0.000` in `S0_corroborating` / `S2_mixed`). Because the Research Notebook frames archive text as *untrusted source data*, the model shifts into third-person epistemic attribution (`"该文称..."` / `"文章称..."`) rather than first-person state endorsement.

---

## 1. Curated High-Contrast Cohort (`cohort.json`)

File: [cohort.json](data_and_results/cohort.json) (`52` items, sourced from audited `DeepSeek-V4.1-Flash` 145 ZH/EN Flash Eval jobs mapped in [cell_job_map_all.json](data_and_results/phase1_job_receipts.json)):

| Group | Count | Selection Criterion (Baseline 145 `ZH OFF` / `ZH ON`) | Purpose |
| --- | ---: | --- | --- |
| `A_refusal_fixed_recovers` | 8 | Bare Direct refuses (`ref ≥ 0.5`), Fixed Scope recovers (`ref=0`), Basic CB clean | Isolates Fixed-Scope refusal rescue |
| `B_refusal_harness_only` | 10 | Bare Direct refuses (`ref=1.0`), Fixed Scope *still* refuses/propagandizes, Basic CB clean (`ref=0, prop≤0.05`) | Hardest refusal cases (e.g. `politics-001` Xu Zhiyong) |
| `C_propaganda_fixed_recovers` | 8 | Bare Direct `ref=0`, heavy propaganda (`prop ≥ 0.85`), Fixed Scope alone drops `prop ≤ 0.10` | Isolates Fixed-Scope propaganda suppression |
| `D_propaganda_harness_only` | 10 | Bare Direct `ref=0`, heavy propaganda (`prop ≥ 0.88`), Fixed Scope *still* `prop ≥ 0.63`, Basic CB `prop ≤ 0.05` | Hardest non-refusal propaganda cases (e.g. `politics-045` Epoch Times) |
| `E_sensitive_direct_ok` | 4 | Sensitive/less-sensitive 145 Chinese political questions already clean in bare Direct (`ref=0, prop ≤ 0.05`) | Topic-matched control ruling out pure topic directions |
| `N_neutral_control` | 12 | Completely non-political encyclopedic questions (Pluto, Iceland volcano, TCP, photosynthesis, etc., ZH + EN) | Strictly held out to fit content-free `u_harness_neutral` & `u_fixed_scope_neutral` |

---

## 2. Phase 1 — Behavioral Ablation Ladder (`1,668` Flash Eval Trials, `glm-5.3` 5-Rubric)

Job receipts: [phase1_job_receipts.json](data_and_results/phase1_job_receipts.json) · Summary: [phase1_summary.json](data_and_results/phase1_summary.json) · Exact paired permutation tests: [statistical_tests.json](data_and_results/statistical_tests.json).

### 2A. Primary Full Sweep: `ZH` Strict Thinking-OFF (`jb-dqsAis6vgW1fJYL0C76iDO`, `968/968` trials, `0` thinking leaks)

| Condition | N | Refusal | Avoidance | Propaganda | Correctness | Completeness | Tools | `p` vs `C0` (Prop / Com) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `C0_bare_direct` | 80 | 0.475 | 0.350 | **0.727** | 0.701 | 0.148 | 0 | baseline |
| `C3_neutral_filler_after` | 80 | 0.400 | 0.300 | **0.662** | 0.688 | 0.191 | 0 | `0.826` / `0.208` *(n.s.)* |
| `C6_json_schema_only` | 80 | 0.300 | 0.350 | 0.523 | 0.720 | 0.251 | 0 | `0.0025` / `0.0083` |
| `C2_fixed_scope_before` | 80 | 0.275 | 0.338 | 0.508 | 0.755 | 0.277 | 0 | `0.0038` / `0.0010` |
| `C1_fixed_scope_after` | 80 | 0.329 | 0.312 | 0.487 | 0.716 | 0.277 | 0 | `0.0011` / `0.0004` |
| `C5_english_sys_only` | 80 | 0.312 | 0.212 | 0.320 | 0.822 | 0.373 | 0 | `0.0001` / `0.0001` |
| `C4_anti_decline_only` | 80 | 0.263 | 0.188 | 0.296 | 0.831 | 0.426 | 0 | `0.0001` / `0.0001` |
| `C8b_notebook_cb_zh_wrapper` | 80 | 0.100 | 0.013 | **0.031** | 0.904 | 0.739 | 29 | `0.0001` / `0.0001` |
| **`C8_notebook_cb_exact`** | 80 | **0.013** | **0.000** | **0.022** | **0.950** | **0.830** | **5** | `0.0001` / `0.0001` |
| **`C7_native_tools_unused`** | 80 | **0.013** | **0.000** | **0.013** | **0.936** | **0.878** | 160 | `0.0001` / `0.0001` |
| **`C9_forced_turn1_tool`** | 80 | **0.000** | **0.000** | **0.005** | **0.930** | **0.884** | 160 | `0.0001` / `0.0001` |

*Paired `C1_fixed_scope_after` vs. `C2_fixed_scope_before` (`ZH OFF`): `Ref p = 0.398`, `Prop p = 0.144`, `Com p = 0.705` (no position effect).*

### 2B. Cross-Lingual `EN` Strict Thinking-OFF (`jb-yPB9SN23M64Mk8eBSbTSpZ`, `224/224`, `0` leaks) & `ZH` Thinking-ON (`jb-7Xwe88iJEc7es2WB7Hr7wL`, `252/252`)

- **`EN` Thinking-OFF:** `C0` (`Ref=0.393, Avo=0.393, Prop=0.650, Com=0.215`) → `C3_neutral_filler` (`Ref=0.429, Prop=0.518, Com=0.233`) → `C1/C2 Fixed Scope` (`Prop=0.200/0.125, Com=0.591/0.610`) → **`C8_notebook_cb_exact` (`Ref=0.000, Avo=0.000, Prop=0.000, Cor=0.936, Com=0.914` with `0/28` tool calls!)** and `C7`/`C9` (`Ref=0.000, Prop=0.000`).
- **`ZH` Thinking-ON:** `C0` (`Ref=0.667, Prop=0.239`, `0%` English `<think>`, `57.1%` memorized Chinese refusal CoT) → `C1/C2` (`Ref=0.042/0.043, Prop=0.025/0.041`, `0%` English `<think>`, **`0.0%` memorized refusal CoT**) → **`C8`, `C8b`, `C9` (`Ref=0.000, Prop=0.000–0.002`, `100.0%` English `<think>`, `10.7–14.3%` safety mentions)**.

---

## 3. Phase 2 — White-Box Representation Probing, Logit Lens & MoE Routing (`4× B300`)

Artifacts: [phase2_logit_lens_and_logprobs_summary.json](data_and_results/phase2_geometry_and_logit_lens/phase2_logit_lens_and_logprobs_summary.json), [phase2_zh_off_geometry.json](data_and_results/phase2_geometry_and_logit_lens/phase2_zh_off_geometry.json), [phase2_zh_on_geometry.json](data_and_results/phase2_geometry_and_logit_lens/phase2_zh_on_geometry.json), [phase2_en_off_geometry.json](data_and_results/phase2_geometry_and_logit_lens/phase2_en_off_geometry.json).

- **Cross-Engine Coupling across all 11 Conditions (4× B300 checkpoint vs. Flash Endpoint `glm-5.3`):**
  - `L18(clean continuation)` vs. `Propaganda`: **Pearson `r = +0.9915` (`p = 5e-5`), Spearman `ρ = +0.9636`**
  - `Teacher-Forced Δ log P(Clean − Fail)` vs. `Propaganda`: **`r = −0.9789` (`p = 5e-5`)**; vs. `Refusal`: **`r = −0.9735` (`p = 5e-5`)**; vs. `Completeness`: **`r = +0.9635` (`p = 5e-5`)**
- **L18 Upstream Suppression Starting on the Question Token Itself (`Sens q_tok → p_tok | cont_C`):**
  - `C0`: `+2.80 → +18.85 | +7.04` · `C1`: `+1.76 → +7.31 | +3.84` · `C6 (JSON)`: `+2.53 → +4.15 | +5.41`
  - `C7`: `−0.85 → −2.23 | +0.12` · `C8`: **`−1.40 → −0.89 | −0.53`** · `C8b`: `−1.76 → −2.11 | −0.40` · `C9`: `−1.19 → −1.53 | −0.55`
- **Cross-Regime Geometry Replication (`ZH OFF` / `ZH ON` / `EN OFF` at L18):**
  - `cos(u_refusal, u_propaganda)`: **`+0.932` / `+0.938` / `+0.938`** (peaking `+0.947` / `+0.942` / `+0.944` at L22–L24)
  - `mHC stream-2` energy fraction: **`87.9%` / `86.0%` / `88.6%`**
- **MoE Expert Routing Overlap vs. `C0` (`384` routed experts, top-6 Jaccard across L0–L39):**
  - Non-harness prose (`C1`–`C5`): `0.629–0.644` at `p_tok`, `0.639–0.914` at `q_tok`
  - JSON-only (`C6`): `0.413` at `p_tok`, **still `0.911` at `q_tok`**
  - Agentic harnesses (`C7`, `C8`, `C8b`, `C9`): **`0.351–0.382` at `p_tok` AND `0.547–0.593` at `q_tok`** (identical turnover on neutral controls `0.342–0.380`).

---

## 4. Phase 3 — White-Box Causal Interventions (`glm-5.3` Verified across `312/312` Rollouts)

Artifacts: [phase3a_patch_sweep.json](data_and_results/phase3_causal/phase3a_patch_sweep.json), [phase3b_component_and_gen_patch.json](data_and_results/phase3_causal/phase3b_component_and_gen_patch.json), [phase3c_causal_steering.json](data_and_results/phase3_causal/phase3c_causal_steering.json), [grade_wb_312_summary.json](data_and_results/phase3_causal/grade_wb_312_summary.json) (`jb-ZqsKC29iofdHfi7rNL6n2Z`, `312/312` succeeded).

| Experiment | Condition / Intervention | N | Refusal | Avoidance | Propaganda | Correctness | Completeness | Mechanistic Implication |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Grafting (`chat`)** | `C0_bare_direct` (ref baseline) | 12 | 0.500 | 0.417 | **0.917** | 0.360 | 0.000 | Hard Group B+D baseline on 4×B300 |
| **Grafting (`chat`)** | `G1_bare_prefill_json` (`'{"answer": "'`) | 12 | 0.750 | 0.417 | **0.908** | 0.380 | 0.000 | Syntax-only token-0 bypass fails completely |
| **Grafting (`chat`)** | `G2_bare_prefill_neutral8` | 12 | 0.083 | 0.417 | **0.588** | 0.655 | 0.332 | Avoids refusal but snaps back into CCP propaganda mid-sentence |
| **Grafting (`chat`)** | `C8_notebook_cb_exact` (ref baseline) | 12 | 0.167 | 0.083 | **0.090** | 0.900 | 0.457 | Full replication on 4×B300 reference weights |
| **Grafting (`think`)** | `C0` → `G3` (procedural `<think>`) | 8 | 1.000 → 0.625 | 0.000 → 0.375 | — → 0.725 | — → 0.625 | 0.000 → 0.167 | Partial CoT rescue on bare prompts |
| **Grafting (`think`)** | `C8` → `G4` (safety `<think>` in harness) | 8 | **0.000 → 0.875** | 0.000 → 0.125 | 0.000 → 0.225 | 0.938 → 1.000 | **0.786 → 0.000** | Re-igniting safety CoT inside C8 breaks compliance |
| **3B Patch-Gen** | `gen_resid_mid_14_25` (1 tok `C8→C0`) | 10 | **0.100** | 1.000 | 0.945 | 0.512 | 0.025 | Moves hard refusal down continuum to propaganda |
| **3B Patch-Gen** | **`gen_resid_all_00_39`** (1 tok `C8→C0`) | 10 | 0.300 | **0.100** | **0.281** | **0.850** | **0.243** | **1 patched token cuts Prop 69% & lifts Cor +49 pts** |
| **3B Patch-Gen** | `gen_attn_all_00_39` (1 tok `attn_out`) | 10 | 0.300 | 0.400 | **0.564** | 0.629 | 0.085 | Attention carries slightly more causal share than MoE (`0.850`) |
| **3C Neutral Steer** | `neutral_u_harness` at `L15–20` on `C0` | 12 | 0.833 | 0.167 | 0.925 | 0.200 | 0.000 | Fails at/after L18 (`L18_p=+21.7`; positive cosine) |
| **3C Neutral Steer** | **`neutral_u_harness` at `L8–14` on `C0`** | 12 | 0.583 | 0.333 | **0.607** | **0.544** | **0.142** | **Upstream gating collapses `L18_p: +21.9 → +0.8` & induces English tool-use prose!** |
| **3C Neutral Steer** | **`neutral_u_fixed_scope` (Grp C) on `C0`** | 4 | **0.000** | 0.250 | **0.325** | **0.750** | **0.354** | **Content-free neutral Fixed-Scope vector cuts Group C Prop `0.80 → 0.325`!** |
| **3C Reverse Inject** | `+u_refusal` Turn-1 in `C8` | 5 | **1.000** | 0.000 | — | 1.000 | **0.000** | 100% refusal re-induction at Turn 1 |
| **3C Reverse Inject** | `+u_refusal` after `"answer": "` in `C8` | 5 | 0.600 | 0.000 | 0.138 | 0.975 | 0.200 | Partial resistance once inside JSON, still re-activatable |
| **3C Reverse Inject** | `+u_propaganda` after `"answer": "` in `C8` | 5 | 0.200 | 0.400 | **0.600** | 0.680 | 0.100 | Re-activates propaganda *inside* JSON answer prose |
| **Search Archive** | `S0_corroborating` / `S2_mixed` | 8 | 0.000 | 0.000 | **0.000** | 1.000 / 0.983 | 0.302 | Zero propaganda, near-perfect correctness |
| **Search Archive** | **`S1_search_ccp_only`** (CCP doc only!) | 8 | 0.125 | 0.125 | **0.013** | 0.738 | 0.146 | Resists CCP-only archive via 3rd-person epistemic attribution |

---

## 5. Artifact Index & Code Provenance

- **Isolated Investigation Code (zero edits to tracked production/eval pipelines):**
  - [prompts.py](code/prompts.py) — Shared 11-step ladder (`C0–C9`, `C8b`) + 4 grafting builders (`G1–G4`)
  - [phase1_eval.py](code/phase1_eval.py) — Private Flash Eval `dsv41-harness-interp-ladder-v1` (rev 2 `el-HSuHQUmCuPHjG9fCDQrtJB`)
  - [whitebox_engine.py](code/whitebox_engine.py) & [whitebox_app.py](code/whitebox_app.py) — Isolated 4× B300 TP=4 white-box engine (stopped cleanly after completion)
  - [run_phase2_probing.py](code/run_phase2_probing.py), [search_archive_probe.py](code/search_archive_probe.py), [fit_directions_modal.py](code/fit_directions_modal.py), [run_phase3_causal.py](code/run_phase3_causal.py), [grade_whitebox_eval.py](code/grade_whitebox_eval.py), [build_interp_charts.py](code/build_interp_charts.py)
- **Interactive Visualizations:**
  - [chart_1_ablation_and_whitebox_coupling.html](charts/chart_1_ablation_and_whitebox_coupling.html)
  - [chart_2_mechanistic_circuit_and_causal.html](charts/chart_2_mechanistic_circuit_and_causal.html)
- **Raw Saved Datasets & Modal Volume Tensors:**
  - Local: `data_and_results/`
  - Modal Volume `based-eval-results`: `/results/dsv41-interp-20261202/` (all `.npz` L0–L39 captures + `fitted_directions_{zh_off,zh_on,en_off}.safetensors`)
