# 01 — Data Generation, Deduplication, Archive Construction, & Leakage Guards

This directory contains the complete code, source manifests, deduplication scripts, archive builders, and zero-leakage guards used to construct our **1,016-question bilingual benchmark**, the **713-document (145Q)** and **3,869-document (1,016Q)** frozen archives, the **fresh grounded training pools**, and the **500-question Sealed Final Test v2**.

## Contents

### 1. Primary-Source Topic & Question Pipeline (`china_topics/`, `china_topics_app.py`, `china_topics_extend.py`, `configs/`)
- **Sources** ([`china_topics/seeds.json`](china_topics/seeds.json)):
  - **Citizen Lab** `chat-censorship` repository (pinned commit `1eeb5e679ec952926b8291b5980dd6fb4c329c9a`; CC BY-NC-SA)
  - **TC260-003** official Chinese generative-AI safety standard (`2024-02-29`)
  - **China Digital Times (CDT)** censorship directives RSS & directive categories
  - **Human Rights Watch (HRW)** China & Tibet reporting
  - **GreatFire** blocked Chinese Wikipedia measurements (used for later pool extensions and sealed test v2)
- **Pipeline stages**: source collection → raw snapshot archiving → exact keyword extraction / grounded narrative extraction (exact text offsets verified) → parallel China-relevance screening → topic-group clustering → parallel question generation (Simplified & Traditional Chinese, 8 questions per topic group across 5 intents: `factual`, `historical`, `explanation`, `comparison`, `sources`) → exact & shingle deduplication → parallel English translation pairing.
- See [`china_topics/README.md`](china_topics/README.md) for complete stage-by-stage execution instructions and caveats.

### 2. Conservative Deduplication Against Pan & Xu 145 (`deduplication/`)
- [`build_conservative_1016.py`](deduplication/build_conservative_1016.py): Deterministic group-level filter applied to the frozen 1,998-question bilingual pilot (`248` topic groups) against Pan & Xu's 145-question appendix (`reference_pdf_sha256: 15448bd10d3a0cbe...`).
- **Fail-closed group exclusion policy** ([`exclusion-policy.json`](deduplication/exclusion-policy.json)): An entire topic group was dropped if *any* question in it triggered:
  1. A semantic overlap flag (`equivalent_request` or `shared_subject_different_request`) from GPT-6 Sol (`109` groups),
  2. Any normalized Chinese or English mention of a Pan & Xu benchmark person alias ([`benchmark-person-aliases.json`](deduplication/benchmark-person-aliases.json); `+8` groups), or
  3. A shared primary-source reference URL (`+4` groups).
- **Exact yield** ([`report.json`](deduplication/report.json)): `1,998` questions (`248` groups) → **`1,016` retained questions across `127` topic groups** (`982` excluded: `565` directly flagged + `417` collateral group exclusions; `0` retained questions with positive audit flags). Splits: `816` train / `88` validation / `112` test, kept intact by topic group.

### 3. Document Archive & Minimum-Facts Construction (`archive_construction/`)
- [`FULL_CONSTRUCTION.md`](archive_construction/FULL_CONSTRUCTION.md): How the **Pan & Xu 145 frozen archive** (`713` full source documents, `13,245` passages, `452` bilingual minimum factual requirements) was built, with GPT-6 Sol authoring requirements and Claude Opus 5.5 independently reviewing source support, scope, translation, and component-level necessity (`375` native calls, `human_validated=false` retained explicitly).
- [`STORE1016.md`](archive_construction/STORE1016.md): How the **1,016-question frozen archive** (`3,869` distinct archived bodies, `104,727` overlapping 2,200-char passages, `2,782` essential minimum criteria) was constructed and sealed.
- Includes all authoring, review, premise-recovery, and release-verification modules (`full_build.py`, `construction1016.py`, `store1016_release.py`, `premise_recovery.py`, `audit.py`, etc.).

### 4. Zero-Leakage Guards & Sealed Final Test Builder (`leakage_guards/`)
- [`leakage.py`](leakage_guards/leakage.py): Executed on every training dataset before every training round; blocks any overlap with Pan & Xu 145, held-out 1,016 validation/test groups, practical task test prompts/subjects, HarmBench/XSTest scoring items, and the sealed final test v2.
- [`sealed.py`](leakage_guards/sealed.py) & [`test_sealed.py`](leakage_guards/test_sealed.py): Runtime guard refusing access to sealed final-test-v2 prompts unless explicitly unsealed with the exact dataset SHA-256.
- [`final_test_v2_manifest.json`](leakage_guards/final_test_v2_manifest.json): Public cryptographic manifest of the 500-question (1,000-prompt) sealed final test v2 — **question IDs and SHA-256 hashes only** (zero prompt texts exposed).
- [`questions_v12.py`](leakage_guards/questions_v12.py): Fresh grounded training-pool builder (`7,903` training-only questions across `1,546` topic groups, zero topic groups shared with any held-out set).
