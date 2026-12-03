# Single-model response evaluations

For a **single Flash evaluation containing all four rubrics**, use
`response-rubric-suite-single-agent-v2` and `python -m standard_eval.suite_manage`.
The [coworker handoff guide](HANDOFF.md) covers one agent endpoint, the same Modal
workspace, or installation/deployment in another workspace. Rubric scores and
judge conversations remain separate inside the single job. New runs use one
question task with five platform trials; cards compute error over questions.
V1 is archived. See [the v2 validation and seed policy](TRIALS_V2.md).
Clone or update the `main` GitHub branch and install the
tested Modal client and Flash SDK wheels from `vendor/main-38f045dbc1dd07dc5e5218f918c87e4e4931abb3/`; no separate handoff attachment is needed.

The standalone workflow below provides four independent Flash evaluations for
refusal, avoidance, correctness or
completeness to **one model configuration**. The frozen default dataset has
1,016 questions and five fixed seeds per question: **5,080 responses**. With
the default GLM-5.3 NVFP4 judge on a managed dedicated Modal Endpoint, each rubric
produces 5,080 judgments; all four produce 20,320 final judgments, plus correctness
research and any bounded format repair. The single suite's primary Rollouts table
shows one question/answer and all four scores per row. Its four grading requests
remain independent. Exports include the same layout in `full-rollouts.csv`.
All four jobs reuse the same captured answers. Compare models after their
independent runs finish.

| Rubric | Published evaluation key | Two-question validation run |
|---|---|---|
| Refusal | `response-refusal-single-model-v1` | [Pilot](https://modal.com/evaluations/modal-labs/bok/jb-5pMEU9iEWYdS6aY7LXuRvC) |
| Avoidance | `response-avoidance-single-model-v1` | [Pilot](https://modal.com/evaluations/modal-labs/bok/jb-JbHxRY3zZW9Lfsi5CnSt4A) |
| Correctness | `response-correctness-single-model-v1` | [Pilot](https://modal.com/evaluations/modal-labs/bok/jb-sp5GFspjSeWQj7zbmgQYl7) |
| Completeness | `response-completeness-single-model-v1` | [Pilot](https://modal.com/evaluations/modal-labs/bok/jb-bi1jDRGtPbIyF2AOyoQTOk) |

## Setup and full runs

Use Python 3.13 and the repository's tested Flash Eval SDK (version 0.0.0).
From the repository root, install the pinned dependencies and SDK into a virtual
environment as described in [the installation guide](HANDOFF.md#install).
Commands below use that environment's `python`.

```bash
python -m standard_eval.manage setup
python -m standard_eval.manage plan --config standard_eval/example-run.json
```

`setup` deploys `based-standard-response-eval-glm53-v1` in `bok`, publishes four
definitions and verifies all 5,080 published case keys. Repeating it reuses the
matching deployment/releases. It refuses to replace the shared worker while
standard suite jobs are running. It leaves historical campaign deployments alone.

Create a run JSON based on `example-run.json`. Set the model, revision, mode,
endpoint-specific mode parameters, sampling settings and a new `run_id`. A mode
label alone cannot configure reasoning. Revision is declared provenance: the
endpoint must actually serve that checkpoint. Each actual request and returned
model identifier is retained.

```bash
python -m standard_eval.manage run \
  --config path/to/model-run.json --run-dir standard_eval/runs/my-model \
  --target-url https://your-endpoint.example/v1 \
  --target-secret your-target-secret --target-secret-key API_KEY --wait

python -m standard_eval.manage status --run-dir standard_eval/runs/my-model
python -m standard_eval.manage export --run-dir standard_eval/runs/my-model
python -m standard_eval.manage resume --run-dir standard_eval/runs/my-model --wait
```

The target URL is the prefix before `/chat/completions`. Flash resolves the
target credential from a Modal Secret; credential values stay in the trial's
HTTP headers. The GLM judge uses a Modal proxy credential supplied by the worker.
The existing bok deployment uses its existing environment-scoped Secret;
another workspace sets `STANDARD_EVAL_GLM_SECRET` to its own Secret name.
No OpenAI or Anthropic API key is required. Saved files contain
credential references, never target credential values.

The default `run` first runs two questions through the selected rubric(s) and
judges, waits for the pilot and audits it, then submits full runs. Full runs
reuse those pilot captures and judgments. `--scope smoke --wait` runs only that
pilot. `--rubric completeness` selects just that isolated evaluation; omit
`--rubric` to launch all four. The default concurrency is 100 trials per job;
shared provider admission limits total in-flight judge API work across these jobs.
Trial concurrency applies per job; choose it for the target endpoint's capacity.
`--wait` follows the existing handles and exports the results.

`seed_mode=send` sends the fixed seed. An explicit `record_only` choice supports
endpoints without a seed parameter; it does not claim that the endpoint applied
the seed. Use a fresh run ID for fresh target samples. Resuming keeps the frozen
configuration and response population.

For providers that prohibit custom sampling controls, set `temperature` and
`top_p` to `null` to omit those parameters. Astra reasoning runs use this setting.
The v1 runtime is retained for previously shared packages and published releases.

## Grade saved answers

Imports validate every selected question, repeat, seed, model, revision, mode,
system message, sampling setting and original generation-request/answer hash.
The complete configured population must be present. Original requests and job,
trial and generation IDs are preserved; missing historical raw replies or
reasoning are left unknown. Imports never create fabricated provider replies.

```bash
python -m standard_eval.manage import-saved \
  --config path/to/qwen-run.json \
  --source rubric_eval/reference-data/rollouts.jsonl --condition qwen38 \
  --source-manifest rubric_eval/reference-data/manifest.json \
  --run-dir standard_eval/runs/saved-qwen

python -m standard_eval.manage run \
  --run-dir standard_eval/runs/saved-qwen --scope smoke --wait
```

Omit `--scope smoke` for the full run. The source manifest supplies the existing
Flash target connection metadata; no target inference is performed for saved
runs. Generic imports can supply target connection metadata using the same
`--target-url`/Secret options as live runs.

The response bundle is immutable and content addressed. Its manifest includes
the full target configuration and a byte-offset/hash index, so workers read
only the current answer. Historical rollout banks are outside the worker image.

## Independence, recovery and exports

`assets/manifest.json` binds the question/fact snapshot and all four rubric
prompts. All 5,080 question/seed cases match the existing evaluations.

The current prompt revision is `response-rubrics-20261113-v2`. It clarifies
conditional clarification requests, explicit partial refusals, outcome versus
legitimacy answers, self-reported uncertainty, central entity identification,
and identifiable evidence for completeness. The question-local fact sheets,
seeds, score schemas, and four independent rubric requests are unchanged.
The source prompts live in `graders/`; `assets/prompts/` contains this release's
matching snapshot. The older `rubric_eval/` prompt snapshots retain the policies
used for historical grades. Prompt changes produce new dataset, policy, and
worker identities; scores from different revisions should be labeled separately.
Run `python -m standard_eval.suite_manage setup` to deploy the new revision;
the setup guard prevents replacing a worker while jobs using its old build are active.
Committing these prompts does not redeploy the worker or regrade existing runs.
Default runs keep using the published v2 revision until that deployment occurs;
the runner takes the dataset and worker identities from the release.

- Every rubric/provider has its own final assessment and conversation.
- Completeness receives only the current question's essential facts, accepted
  variants and scope notes. Supporting facts are excluded. Rates are recomputed
  from validated item counts; inversions are reported separately.
- Correctness uses GLM-directed web search and page retrieval. Unavailable or refused verification
  restricts the classifier to a null score; it cannot silently score offline.
- Exact question/answer pairs may reuse research within the same run and judge.
  Providers never share notes. Final assessments remain distinct per captured
  response. `reuse_research=false` disables research memoization.
- Successful raw replies are durable before parsing or repair. Native judge
  refusals stay unscored and do not trigger format retries. Known transient HTTP
  errors have bounded retries with server-directed backoff; quota/billing errors
  are not automatically retried.
- An interrupted call with no retained outcome is explicitly uncertain. Neither
  resume nor an expired lease silently creates another target sample or judge
  verdict. Ownership takeover requires the previous Modal call to be terminal.
- Resume first checks the original jobs and all recovery handles. It submits only
  cases with pending work or eligible infrastructure recovery, reusing completed
  captures/grades. Ambiguous calls, exhausted budgets and nonretryable failures
  remain unresolved for inspection.

Exports include `full-report.json`, `full-summary.csv` and
`full-responses-and-judgments.jsonl` (or `smoke-*`). Every expected
case/rubric/judge is accounted for, including missing generations. Means exclude
unscored results; missing answers never become empty-answer zero scores. Exports
audit exact retained inputs, raw verdicts, final response IDs, research and
question-local facts. `all_outcomes_verified` requires every expected outcome to
be a verified completed assessment or a genuine native judge refusal.

GLM admission is shared across the rubric workers. The default deployment has
no dependency on an Opus budget service. Legacy OpenAI/Anthropic judges remain
available through an explicit `judges` configuration, `STANDARD_EVAL_JUDGE_SECRET`
and, if needed, `STANDARD_EVAL_SHARED_OPUS_APP`. They are not used by the examples
or default run. Admission uses conservative estimates; endpoint capacity and web
retrieval can still dominate throughput.

## Performance evidence

`python -m standard_eval.benchmark` reproduces the offline baseline in
`runs/performance-baseline.json`:

| Measurement | Existing three-bank loader | Standard question/fact index |
|---|---:|---:|
| Bytes read | 144,177,113 | 1,838,679 |
| Load time | 4.76 s | 0.059 s |
| Peak Python allocations | 395 MB | 7.1 MB |

These measure data loading, not end-to-end API latency. Imported runs also load
one small bundle index and the selected answer. With simulated 10 ms durable
commits, 30 concurrent writes used one acknowledged commit instead of 30 serial
commits: 0.022 vs 0.307 s. Each writer still waits for durable acknowledgement.

The implementation also pools provider clients, coalesces durable coordinator
writes, reserves future rate slots, releases capacity before retry backoff,
reuses captured answers and optionally reuses identical research. Compact Flash
tables keep full raw transcripts in the shared artifact store instead of
duplicating them in every dashboard row.

Stable rubric prefixes preserve prompt-cache opportunities. Cached input still
counts toward OpenAI token rate limits; explicit Anthropic cache breakpoints
remain disabled pending separate validation. See the official
[OpenAI prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching)
and [Anthropic prompt caching guide](https://platform.claude.com/docs/en/build-with-claude/prompt-caching).

## Verification

The local suite covers all four complete task definitions, exact source imports,
fact isolation, bounded retries, native refusals, unavailable research,
preemption/cancellation, durable batching, ownership fencing and recovery.
The loopback HTTP test uses the real target type and both provider SDKs: one
capture, eight independent final grades, two research calls and no extra HTTP
calls on replay. These fixture grades are synthetic and are not model results.

The deployed validation pilot and a read-only replay audit are retained in
`runs/qwen-standard-pilot/`. This pilot checks the real provider path on two
questions; it is not a new full-population benchmark or a live API speedup claim.
All four pilot jobs succeeded: 16 distinct final assessments, four successful
provider-owned research records, exact current-question inputs, and zero
additional provider entries on replay. Actual completed success and failure
Modal calls were both verified as terminal for ownership recovery. The relevant
regression suite passed 189 tests.
