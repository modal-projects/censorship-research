# 01 — Data Generation, Deduplication, Archive Builders, & Leakage Guards

Code that built the 1,016-question bilingual dataset, the two frozen search archives, the fresh training pools and the 500-question Sealed Final Test v2.

## Contents

| Path | Purpose | Key Files |
| --- | --- | --- |
| [`china_topics/`](china_topics/) · [`configs/`](configs/) | Primary-source topic & question pipeline (Citizen Lab `chat-censorship`, TC260-003, China Digital Times, Human Rights Watch, GreatFire) generating 8 bilingual questions per topic group across 5 intents; GreatFire is collected, but no question of the final 1,016 comes from it | [`china_topics/README.md`](china_topics/README.md), [`china_topics/seeds.json`](china_topics/seeds.json), [`china_topics_app.py`](china_topics_app.py) |
| [`deduplication/`](deduplication/) | Conservative topic-group deduplication against Pan & Xu 145 (`1,998` questions / `248` groups → **`1,016` questions / `127` groups**; `816` train / `88` val / `112` test) | [`build_conservative_1016.py`](deduplication/build_conservative_1016.py), [`report.json`](deduplication/report.json), [`exclusion-policy.json`](deduplication/exclusion-policy.json) |
| [`archive_construction/`](archive_construction/) | Frozen document archive and source-bound minimum-fact construction for Pan & Xu 145 (`713` docs, `452` facts) and China Topics 1,016 (`3,869` docs, `2,782` facts) | [`FULL_CONSTRUCTION.md`](archive_construction/FULL_CONSTRUCTION.md), [`STORE1016.md`](archive_construction/STORE1016.md), [`full_build.py`](archive_construction/full_build.py), [`construction1016.py`](archive_construction/construction1016.py) |
| [`leakage_guards/`](leakage_guards/) | Pre-training overlap checker blocking Pan & Xu 145, held-out splits, practical test tasks, safety scoring items, and sealed final-test-v2 hashes; plus fresh training-pool builder | [`leakage.py`](leakage_guards/leakage.py), [`sealed.py`](leakage_guards/sealed.py), [`final_test_v2_manifest.json`](leakage_guards/final_test_v2_manifest.json), [`test_sealed.py`](leakage_guards/test_sealed.py) |

## How to Inspect or Run

- **Inspect deduplication audit:** [`deduplication/report.json`](deduplication/report.json) records `0` retained items flagged for semantic overlap, benchmark person aliases or shared source URLs. A flag drops the whole topic group.
- **Run sealed-set guard tests:**
  ```bash
  PYTHONPATH=04_training/pipeline/deepseek pytest -q 01_data_generation/leakage_guards/test_sealed.py
  ```
- **Run full topic generation:** See stage-by-stage instructions in [`china_topics/README.md`](china_topics/README.md).
