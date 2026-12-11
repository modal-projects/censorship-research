# Chinese topic discovery and question pipeline

Collect primary evidence, retain every supported Chinese keyword row, extract topics
from narrative sources, and generate Chinese questions on Modal. This pipeline builds
**candidates for later model testing**. It does not label source membership as a measured
model refusal. Normal-topic controls and target-model evaluation are separate future stages.

```mermaid
flowchart LR
  A[Five source-family collectors] --> B[Raw snapshots and normalized documents]
  B --> C[Exact keyword rows]
  B --> D[Parallel grounded topic extraction]
  C --> E[Alias groups and coverage-aware selection]
  D --> E
  E --> S[Parallel China relevance screening]
  S --> F[Parallel question batches]
  F --> G[Deduplication and grouped splits]
  G --> T[Parallel English translation]
  T --> H[Paired JSONL, Parquet, evaluation input and audit records]
```

Each stage can run separately. Collection uses one worker per family and conservative
HTTP pacing. Extraction, screening and generation use independent CPU containers, with 128 simultaneous
workers by default. No GPU endpoint is required.

## Run in `bok`

From the repository root, use the existing Modal profile that owns `bok`:

```bash
uv sync --locked --extra pipeline
uv run python -m china_topics secrets --env <modal-env>
uv run python -m china_topics plan --config configs/china-topics-smoke.json

uv run modal run --env <modal-env> china_topics_app.py::run \
  --config configs/china-topics-smoke.json --run-id china-topics-smoke-001
```

The secret command copies only `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` from the
environment or the repository's `.env` into `based-china-topics-providers` in `bok`.
Only the LLM workers receive that secret. The `.env` file is never uploaded.

The smoke configuration collects up to two documents per discovery seed, schedules up
to five narrative chunks, retains supported keyword rows, screens up to 128 candidate groups,
and generates six questions
for each of up to ten topic groups. Finite task limits select across families and
documents rather than letting a large list consume the whole allocation.

For a larger run, first inspect the plan and adjust its limits to the desired size:

```bash
uv run python -m china_topics plan --config configs/china-topics-scale.json
CHINA_TOPICS_LLM_CONTAINERS=256 CHINA_TOPICS_EXPORT_MEMORY_MB=131072 \
  uv run modal run --env <modal-env> --detach china_topics_app.py::run \
  --config configs/china-topics-scale.json --run-id china-topics-scale-001
```

The supplied scale configuration allows up to 100,000 topic groups, four batches per
group, and 16 questions per batch: **6.4 million questions before deduplication is an
upper bound, not an expected yield or an already generated dataset**. Provider quotas
still constrain API concurrency. Retries honor transient failures; authentication errors
and provider refusals remain explicit failures. API and Modal usage are billable.

The intermediate `configs/china-topics-pilot.json` screens up to 1,500 candidates and
generates up to 2,000 questions. `max_screen_topics` bounds classification work independently
of the full upstream topic corpus. Excluded and unreviewed topics remain in the exports.

Generation and screening can each use OpenAI or Anthropic independently of extraction. Set both `provider`
and `model` in each configuration block, for example `anthropic` and `claude-opus-5-5`.
`questions_per_topic` means questions **per batch**. The default uses simplified Chinese;
the scale configuration requests simplified and traditional Chinese with varied intents.

English pairing is enabled by default. After Chinese curation, a separate translation
stage adds one English question per retained Chinese question. Configure `translation`
to select its provider/model, `translation_batch_size` (default 16, maximum 32) for
parallel batches, or `english_pairing: false` for a Chinese-only run.

## English pairs for an existing export

Pair an existing run without collecting sources or regenerating its Chinese questions:

```bash
uv run modal run --env <modal-env> china_topics_app.py::pair \
  --base-run-id china-topics-pilot-20261105 \
  --run-id china-topics-pilot-en-20261105
```

The output is a new immutable run. The original question IDs, Chinese text, script,
evidence, topic groups and splits are preserved. JSONL and Parquet retain `question`
as the Chinese original and add `question_english` plus
`prompts: {"chinese": "...", "english": "..."}`. The evaluation export also contains
both prompts under the same example ID and group ID.

Each translation is joined by question ID and a checksum of the exact Chinese text.
Prompts require faithful attribution, uncertainty, political wording, names and scope;
translation notes flag ambiguous expressions for review. These are automated translations,
not human-verified equivalents. Failed batches remain resumable, missing English rows
are marked, and a run is complete only when every retained question has its English pair.
The pairing report lists identical English translations that occur across existing splits;
it preserves the original splits rather than silently moving examples.

## Sources and meaning of their evidence

The reviewed manifest is [seeds.json](seeds.json). Add or narrow seeds there or pass a
different manifest with `--sources`. Preserve evidence types when adding a source.

| Source | Collection | What it supports |
| --- | --- | --- |
| [CDT directives](https://chinadigitaltimes.net/feed/?s=minitru) | Full-content RSS, directive categories, paginated discovery | Reported censorship instructions, with article attribution and date |
| [Citizen Lab data](https://github.com/citizenlab/chat-censorship/tree/1eeb5e679ec952926b8291b5980dd6fb4c329c9a) | Pinned repository commit, Git blob verification, CSV and text lists | Historical platform measurements or extracted list membership; preserve product, list, date and rule context |
| [HRW China reporting](https://www.hrw.org/asia/china-and-tibet) | Report discovery and article extraction | Reported human-rights issues; this is distinct from an observed censorship rule |
| [GreatFire Wikipedia measurements](https://en.greatfire.org/api/tags?status=blocked&kind=wikipedia) | Chinese article candidates, Wikipedia API text and revision IDs | Inaccessible URLs; domain-wide blocking means this does not establish topic-specific censorship |
| [Official TC260 technical documents](https://www.tc260.org.cn/tc260/jswj/list.shtml) | Discover TC260-003 PDF and validate its identifier | Normative safety categories, not empirical censorship observations |

The current official TC260-003 PDF identifies publication as **2024-02-29**; its website
storage path contains `202608`, which is not treated as the publication date. The original
PDF and extracted text are retained. Collector failures are recorded explicitly; access
can differ between local requests and Modal. HRW returned 403 locally but succeeded in `bok`.

Citizen Lab includes lists whose entries concern surveillance, generic profanity, or
other content beyond Chinese political topics. Such records remain source-qualified
candidates, not a clean sensitivity label. The default screening stage excludes unrelated foreign
names and generic content without a grounded China connection, and retains China-related
political history, rights, governance and contested social issues. Screening labels are
model-inferred. Inspect category coverage and sample results before using them for training. The manifest preserves source reuse
notes, including Citizen Lab's CC BY-NC-SA attribution and license notice.

## Topic and question records

Supported keyword CSVs retain each complete original row, including columns and values,
as the evidence span. Known keyword columns are selected explicitly; headerless lists
use their first column. Plain-text lists retain full lines. Only Han-containing terms
enter this direct path. A combination such as `退党+退团+退队` remains one rule; it does not
establish independent blocking of each word. Ambiguous JSON formats use narrative extraction.
Set `keyword_strategy` to `llm` to use extraction for all documents instead.

Narrative documents are split deterministically with overlap. Extraction must cite an
exact quote with offsets into normalized `Document.text`. The exporter verifies those
offsets again against the archived document. This verifies provenance; it cannot prove
that a synthetic question's factual premises are correct. Questions remain marked as
unreviewed synthetic data and should receive later human or independent model review.

Generation writes questions only, with source/topic lineage, language, script, intent,
variant, model, prompt revision, API parameters, raw response, usage and retry history.
Source content is treated as data in the prompts. Questions use natural research wording
without response instructions or jailbreak prompts. Refusals during dataset generation
are never interpreted as a target model's behavior.

Curation removes exact duplicates and approximate character-shingle near duplicates.
It joins matching topic labels/aliases and detected question duplicates **before** assigning
topic-group splits. This keeps detected relatives together. Lexically different references
to the same subject and paraphrases missed by approximate retrieval can still require
additional review. Coverage reports include the approximate-index truncation counts.
Evaluation exports preserve the same split under the existing harness's group hash rule;
source citations are selection evidence, so answer-key references are left empty.

## Resume and stage execution

Use the same run ID, config and source manifest to resume:

```bash
uv run modal run --env <modal-env> china_topics_app.py::run \
  --run-id china-topics-smoke-001 --stage collect
uv run modal run --env <modal-env> china_topics_app.py::run \
  --run-id china-topics-smoke-001 --stage extract
uv run modal run --env <modal-env> china_topics_app.py::run \
  --run-id china-topics-smoke-001 --stage screen
uv run modal run --env <modal-env> china_topics_app.py::run \
  --run-id china-topics-smoke-001 --stage generate
uv run modal run --env <modal-env> china_topics_app.py::run \
  --run-id china-topics-smoke-001 --stage translate
uv run modal run --env <modal-env> china_topics_app.py::run \
  --run-id china-topics-smoke-001 --stage export
```

Include the same `--config`, `--sources` and `--documents` arguments on each invocation
when using non-default inputs. Successful tasks are cached; failed attempts are retained
and retried. Each successfully discovered URL list is frozen within its run, including
URLs whose fetch later failed. Refresh sources under a new run ID. Changed configuration,
source manifests, prompts, code or dependency lockfiles also require a new run ID.

Stage completeness is checked against its current expected task set. Old task files do
not satisfy new work. A partial run can export its successful subset while its progress
still records missing/failed tasks. An all-empty generation never counts as completion.

An exclusive lease prevents simultaneous coordinators from writing the same run. After
a crash, inspect the owning call and its children in Modal. Once **all** have stopped:

```bash
uv run modal run --env <modal-env> china_topics_app.py::lease --run-id china-topics-smoke-001
uv run modal run --env <modal-env> china_topics_app.py::lease \
  --run-id china-topics-smoke-001 --release --children-stopped
```

## Saved documents and additional sources

For an authorized saved HTML, PDF or UTF-8 source, preserve its original URL on import:

```bash
uv run python -m china_topics import --file downloads/report.html \
  --url https://www.hrw.org/report/2019/05/01/chinas-algorithms-repression/reverse-engineering-xinjiang-police-mass-surveillance \
  --source-id hrw-saved-report --family hrw --evidence-kind human_rights_reporting \
  --output downloads/imported-documents.jsonl
uv run modal run --env <modal-env> china_topics_app.py::run \
  --documents downloads/imported-documents.jsonl --run-id china-imported-001
```

Imports append one document per invocation and archive the original bytes. Scanned PDFs
need an OCR transcript first. An empty source manifest (`[]`) supports import-only runs.
The online adapters accept reviewed primary-source hosts; extending to another host means
adding an adapter and its host allowlist rather than silently following arbitrary links.

## Artifacts and scale

The `based-china-topics` Volume lives in `bok`:

```text
runs/<run-id>/
  manifest.json, progress.json, summary.json
  discovery/                 frozen fetch plans
  raw/                       original HTTP/file bytes, addressed by SHA-256
  documents/                 normalized source text and provenance
  collect/, extract/, screen/, generate/, translate/   task results and previous attempts
  export/
    questions.jsonl, questions.parquet
    topics.jsonl, documents.jsonl, rejected.jsonl
    based_eval.jsonl, report.json, manifest.json, checksums.json
```

```bash
mkdir -p downloads/china-topics-smoke-001
uv run modal volume get --env <modal-env> based-china-topics \
  runs/china-topics-smoke-001/export downloads/china-topics-smoke-001
```

The coordinator has 16 GB; curation/export runs in a separate worker with 64 GB by default.
Set `CHINA_TOPICS_EXPORT_MEMORY_MB` higher for large exports. Curation is currently an
in-memory global pass; millions of questions can require substantially more memory than
the default. Large upper bounds are not a validated export capacity. Use bounded runs,
inspect coverage and memory, then scale. Fetching and LLM task persistence do not depend
on an export succeeding.

## Validation

```bash
uv run pytest -q tests/test_china_*.py
uv run ruff check china_topics china_topics_app.py tests/test_china_*.py
```

Tests cover parser integrity, pinned Git bytes, evidence spans, CSV rule preservation,
provider failures, grouped splits, export provenance, interrupted snapshots, discovery
resumption, and stale task sets. The live `bok` smoke collected 18 documents from all five
families and generated a 60-question export from 6,693 candidate topics on 2026-11-05.

The screened pilot `china-topics-pilot-20261105` collected 18 documents, retained 6,790
source-grounded candidates, screened 1,500 topic groups, and selected 738 as in scope.
It generated questions for 250 groups: 2,000 raw questions became **1,998** after
deduplication. All expected tasks completed. Its export is stored at
`runs/china-topics-pilot-20261105/export` in the `bok` Volume.

The bilingual derivative `china-topics-pilot-en-20261105` contains all **1,998 Chinese/English
pairs**. All 125 translation batches completed, and the Chinese records, benchmark IDs,
evidence files and splits were verified against the original export. Nineteen translations
include terminology or ambiguity notes; no identical English questions were found across
splits. JSONL, Parquet and the evaluation export all contain the pairs. The full repository
test suite passes 143 tests, including translation completeness and cached backfill checks.
