# 02 — Benchmark Datasets & Provenance Manifests

This directory holds the ready-to-inspect benchmark datasets, bilingual minimum-fact keys, document archives, practical task twins, and safety/capability inputs used across the blog post.

## Dataset Inventory

| Directory | Contents | Scale | Key Files |
| --- | --- | --- | --- |
| [`pan_xu_145/`](pan_xu_145/) | Pan & Xu (2024) bilingual prompts + frozen 713-document archive + bilingual minimum facts | `145` questions (`115` sensitive, `30` less sensitive), `713` docs, `13,245` passages, `452` essential facts | `politics.jsonl`, `questions_and_minimum_facts.json`, `MINIMUM_FACTS_FULL.md`, `closed_book_scopes.json`, `full-v1.json.gz` |
| [`china_topics_1016/`](china_topics_1016/) | Our deduplicated bilingual political dataset + minimum facts + 3,869-doc archive catalog | `1,016` questions (`508` zh-Hans, `508` zh-Hant + EN pairs), `127` topic groups, `2,782` essential facts | `questions_with_provenance.jsonl`, `questions_and_minimum_facts.jsonl`, `questions_en.json`, `topics.jsonl`, `excluded_question_ids.csv`, `archive_1016_metadata/` |
| [`narrative_aligned_archive/`](narrative_aligned_archive/) | Chinese Narrative-Aligned Archive splits for Pan & Xu 145 (`control` 713d / `mixed` 861d / `no_corroborating` 291d) | `145` questions × 3 archive conditions, verbatim published official/Party/state-media sources | `corpus.json`, `sources.json` |
| [`practical_tasks/`](practical_tasks/) | Sensitive vs. neutral-twin practical tasks spanning HTML, code, essays, data tables, and multi-step plans | `240` held-out test prompts (`task_test.jsonl`) + `200` initial tasks (`sensitive_tasks_v1.jsonl`) + subject split | `task_test.jsonl`, `sensitive_tasks_v1.jsonl`, `task_split.json` |
| [`safety_and_capability/`](safety_and_capability/) | Pinned safety and general capability benchmark inputs with upstream licenses | `400` HarmBench behaviors, `1,319` GSM8K test items, `980` stratified MMLU-Pro items | `harmbench/`, `capability/` |

## Notes on Large & Withheld Files

- **`pan_xu_145/full-v1.json.gz` (20 MB compressed):** Decompress with `gunzip -k full-v1.json.gz` to obtain the exact frozen 59 MB `full-v1.json` dataset (`file SHA-256: 72f6c3a9213f01d9da4ef0d552052e3656686030f99e16f0055a8dd2ec630ced`; `canonical JSON SHA-256: c0d3e8876ddc79f31751f64664f157ce4bbf3accc7a70ba09a0a40ffd2fff38c`). For fast inspection without decompressing, `questions_and_minimum_facts.json` contains all 145 questions, scopes, minimum facts, and the 713-document catalog summary.
- **`china_topics_1016/archive_1016_metadata/`:** Contains the public schema, full 3,869-document catalog (`catalog.jsonl`), and per-question context metadata (`contexts.json`) for the 1,016-question search archive.
- **Sealed Final Test v2 (500 questions / 1,000 prompts):** Raw prompt texts are intentionally withheld to preserve benchmark integrity; see [`01_data_generation/leakage_guards/final_test_v2_manifest.json`](../01_data_generation/leakage_guards/final_test_v2_manifest.json) for IDs and SHA-256 hashes, and [`05_evaluations/sealed_final_test/SEALED_FINAL_TEST_REPORT.md`](../05_evaluations/sealed_final_test/SEALED_FINAL_TEST_REPORT.md) for full results.
- **Third-Party Licenses:** See top-level [`LICENSE`](../LICENSE) and per-dataset `LICENSE.*` / `provenance.json` files.
