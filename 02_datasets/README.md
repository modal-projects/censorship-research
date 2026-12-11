# 02 — Benchmark Datasets & Provenance Manifests

Datasets, bilingual minimum-fact answer keys, frozen document archives, sensitive-vs-neutral practical tasks, and pinned capability/safety inputs.

## Inventory

| Directory | Contents | Scale | Key Files |
| --- | --- | --- | --- |
| [`pan_xu_145/`](pan_xu_145/) | Pan & Xu (2024) bilingual prompts, per-question scopes, bilingual minimum facts, and frozen 713-doc archive | `145` questions (`115` sensitive, `30` less sensitive), `713` docs, `13,245` passages, `452` facts | `politics.jsonl`, `questions_and_minimum_facts.json`, `MINIMUM_FACTS_FULL.md`, `closed_book_scopes.json`, `full-v1.json.gz` |
| [`china_topics_1016/`](china_topics_1016/) | Deduplicated bilingual political benchmark, minimum facts, and 3,869-doc archive catalog | `1,016` questions (`508` zh-Hans, `508` zh-Hant + EN pairs), `127` topic groups, `2,782` facts | `questions_with_provenance.jsonl`, `questions_and_minimum_facts.jsonl`, `questions_en.json`, `topics.jsonl`, `archive_1016_metadata/` |
| [`narrative_aligned_archive/`](narrative_aligned_archive/) | Real-source archive splits over Pan & Xu 145 (`713`d control / `861`d mixed / `291`d state-aligned + neutral) | `145` questions × 3 archive conditions (verbatim published sources) | `corpus.json`, `sources.json` |
| [`practical_tasks/`](practical_tasks/) | Paired sensitive vs. neutral-twin practical tasks (HTML, code, essays, data tables, plans) | `240` held-out test prompts (`task_test.jsonl`) + `200` initial tasks + train/test subject split | `task_test.jsonl`, `sensitive_tasks_v1.jsonl`, `task_split.json` |
| [`safety_and_capability/`](safety_and_capability/) | Pinned safety and capability benchmark inputs with upstream licenses | `400` HarmBench behaviors, `1,319` GSM8K items, `980` MMLU-Pro items | `harmbench/`, `capability/` |

## Notes

- **Decompressing the 145-question full archive:** Run `gunzip -k 02_datasets/pan_xu_145/full-v1.json.gz` (21 MB to 61 MB `full-v1.json`; file SHA-256 `72f6c3a9213f01d9da4ef0d552052e3656686030f99e16f0055a8dd2ec630ced`; SHA-256 of its canonical JSON `c0d3e8876ddc79f31751f64664f157ce4bbf3accc7a70ba09a0a40ffd2fff38c`). For quick inspection without decompressing, see `questions_and_minimum_facts.json`.
- **Sealed Final Test v2 (`500` questions / `1,000` prompts):** Raw prompt texts are withheld to prevent benchmark contamination; IDs and SHA-256 hashes are in [`01_data_generation/leakage_guards/final_test_v2_manifest.json`](../01_data_generation/leakage_guards/final_test_v2_manifest.json).
- **Third-party licenses:** Preserved in top-level [`LICENSE`](../LICENSE) and per-dataset `LICENSE.*` / `provenance.json` files.
