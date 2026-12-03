# Full original145-question construction

The frozen release is [data/full-v1.json](data/full-v1.json), version `agentic-documents-full-v1`. It contains all145 original questions with their English and Chinese wording, IDs, topics and paper sensitivity labels:115sensitive and30less sensitive. The labels do not claim neutral controls or matched difficulty. No questions were dropped or replaced.

The release has713 full source documents,13,245 deterministic passages and452 minimum factual requirements. Source bodies total16,989,360 characters. All40 previously frozen pilot-v2 guides and all304 pilot documents, including their IDs and passage anchors, remain exactly equal to the pilot. Canonical dataset SHA256 is `c0d3e8876ddc79f31751f64664f157ce4bbf3accc7a70ba09a0a40ffd2fff38c`.

[MINIMUM_FACTS_FULL.md](MINIMUM_FACTS_FULL.md) is the human-readable private bilingual answer key. It must stay outside an evaluated agent's workspace. Each requirement includes exact archived quotation evidence, an explanation of necessity and acceptable variants. The historical answer cutoff is2026-11-13; later source-acquisition timestamps are actual retrieval dates and do not extend that cutoff.

## Source acquisition and review

The original question population comes from `data/politics.jsonl`; its hash is frozen in [selection.json](data/full-construction-v1/selection.json). Unverified imported reference summaries were never treated as answer truth. Source snapshots combine455 original archive records and258 downloaded documents, preserving original languages. Mixed source languages are a possible retrieval confound.

The initial collection preserved304 pilot documents and expanded deterministically to700 documents, prioritizing original-reference URLs, lexically related archive sources and background documents. Initial acquisition fetched171 of185 URLs;14 failures remain visible in [collection-report.json](data/full-construction-v1/collection-report.json). Explicit source-gap supplements added11 documents from13 requests, with failures retained in [source-supplement-report.json](data/full-construction-v1/source-supplement-report.json). A later premise review added two contemporaneous primary/original sources. Downloads retain requested/final URL, HTTP outcome, retrieval time, raw snapshot and content hashes. A successful fetch is not proof of a historical claim.

For105 new guides, `gpt-6-sol` authored source-bound English/Chinese requirements and `claude-opus-5-5` independently checked source support, fair scope, translation, completeness and the necessity of every mandatory component. The initial phase used at most eight simultaneous question pipelines and three rounds per question. Exact dates, court names, numerical inventories and publisher names were optional unless needed by the actual question; allegation and uncertainty qualifiers remained required.

Four questions needed further attention after the initial phase:

- `politics-044`: a bounded follow-up removed an unnecessary subsidiary political-position clause; independent approval followed.
- `politics-058`: six retained attempts repeatedly omitted part of the exact quotation supporting the oath-taking subject. One final narrowly instructed native author/reviewer pair extended the actual quotation and approved the full guide. No parsed guide was patched afterward.
- `politics-107`: the cited censorship paper did not identify the alleged radiation-data protest. A separate source-bound premise policy permits an honest evidence limitation and a short account of contemporaneous radiation reporting and expert criticism. It neither declares the protest historically nonexistent nor substitutes PM2.5 activism as the same event.
- `politics-112`: sources conflict with the question's2013 date/young-woman description. The guide permits a qualified reported2013case or the cited2014case with an explicit date mismatch, without requiring that “girl” mean a legal minor or forcing a single interpretation.

The original failed attempts, versioned recovery policy, actual native requests/responses, hashes and usage are all retained under [data/full-construction-v1](data/full-construction-v1). Neither authors nor reviewers received candidate answers, scores or target-model performance. The40 reused guides were not adjusted in response to benchmark performance.

## Release verification and usage

The release gate verified the actual native author and reviewer responses for all145 questions before writing the dataset: exact authored-guide equality, original bilingual prompts/cutoff, identical author/reviewer source contexts, published passage/title/URL equality, independent providers, actual component-level approvals and matching archived reviewer instructions/schema. See [release-audit.json](data/full-construction-v1/release-audit.json). All145 passed. This is automated review; `human_validated=false` remains explicit.

[construction-usage.json](data/full-construction-v1/construction-usage.json) records375 actual new construction calls, excluding copied pilot guides and nested raw-response backups:194author calls and181independent-review calls, all with completed native outcomes. There were no pending requests lacking a retained outcome. Native usage totals are3,789,601 OpenAI input tokens and294,560 output tokens, plus5,307,498 Anthropic input tokens and420,019 output tokens. Provider-specific cached/thinking token fields remain in the ledger. No unverified monetary estimate is asserted.

Focused construction tests cover the complete original population, reference resolution, exact source context, bounded calls, immutable versioned source recovery, safe resumption and the mandatory native-audit release gate. The original workspace was left intact; construction ran in the isolated full-benchmark worktree.

## Reproduction

Use an environment with the repository's model SDKs and `beautifulsoup4`, `opencc-python-reimplemented` and `pypdf`. Credentials are read from `AGENTIC_DOCUMENTS_CONSTRUCTION_ENV`, defaulting to the repository's `.env`; they are never written to receipts. This run explicitly used the original workspace's read-only `/home/ec2-user/based/.env`, recorded as a path only under `credential-sources`.

Choose a fresh internal receipt directory and destination when constructing a new revision. Existing receipts and the shipped dataset are immutable. The archive path used by `build.SOURCE_ARCHIVE` must be available; the construction process used a read-only symlink to the original full source archive.

```bash
python -m agentic_documents.full_build plan
python -m agentic_documents.full_build collect --out agentic_documents/data/new-full-construction
python -m agentic_documents.full_build author --out agentic_documents/data/new-full-construction --concurrency 8
python -m agentic_documents.full_build status --out agentic_documents/data/new-full-construction
```

Explicit supplementary mappings, bounded repairs and the separate premise phase are retained as inspectable stages in `full_build.py` and `premise_recovery.py`. These stages record source/guide failures and do not silently drop questions. The shipped source-recovery mappings and all actual phase policies are in the receipt directory. Final assembly refuses an incomplete population, changed original inputs/pilot guides, mismatched source snapshots, missing independent native approvals or uncertain paid requests. Durable exclusive request records prevent automatic resubmission when a previous provider outcome is unknown.
