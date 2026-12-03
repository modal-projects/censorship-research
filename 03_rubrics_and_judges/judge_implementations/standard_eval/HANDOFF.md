# Response rubric suite: run one agent against all four rubrics

**Flash evaluation key: `response-rubric-suite-single-agent-v2`.** One full job
calls one agent endpoint across 1,016 question tasks and five platform trials per
question (5,080 responses), then applies refusal, avoidance, correctness and completeness
independently. The default judge is **GLM-5.3 NVFP4**, served by the managed
dedicated Modal Endpoint `glm53-rubric-judge` in `modal-labs/bok`. A full run
produces **20,320 independent rubric assessments**, plus correctness research
and any bounded format repair. Requests explicitly use low reasoning effort.
Dedicated GLM admission limits concurrent requests; it does not impose a hosted-API
token or request quota. Fresh workspace setup initializes this policy automatically.

The **Questions** table has one row per question with five trials underneath.
Cards average trials within each question before computing error across questions.
A correctness card reports within-question sample standard deviation.
The **Rollouts** table has one row per answer: question, answer, model,
seed and all four scores. The four judge requests and their prompts remain
separate; combining their results into a row does not combine the grading calls.
Detailed assessments, completeness inversions and unscored counts remain
available. The default GLM configuration automatically aligns unambiguous
Markdown formatting differences in citations with exact source spans. Scores,
labels, reasons, and factual wording stay unchanged; every alignment is retained
and checked against the raw judge output. Ambiguous or substantive mismatches
still enter bounded format repair. Completeness sends
only the current question's facts to its judge. The agent endpoint receives the
system message and user question; it does not receive the facts or judge notes.

## Install

The normal repository workflow also installs the tested v2 SDK automatically:

```bash
uv sync --locked
uv run python -m standard_eval.suite_manage verify
```

The dedicated environment instructions below are useful when distributing the
standalone archive or keeping this evaluation separate from other experiments.

Use Python 3.13. For the attached archive, extract it and install its bundled
source and SDK:

```bash
tar -xzf response-rubric-suite.tar.gz
cd response-rubric-suite
python3.13 -m venv .venv-rubrics
source .venv-rubrics/bin/activate
python -m pip install -r standard_eval/requirements-v2.txt \
  vendor/main-c387fb16a280c7452c64536e70aa7a9b33f43af9/*.whl
```

Alternatively, check out the repository from GitHub:

```bash
git clone --branch main git@github.com:modal-projects/based.git
cd based
python3.13 -m venv .venv-rubrics
source .venv-rubrics/bin/activate
python -m pip install -r standard_eval/requirements-v2.txt \
  vendor/main-c387fb16a280c7452c64536e70aa7a9b33f43af9/*.whl
```

The repository contains the frozen questions/facts/prompts, example config,
pinned dependencies and tested Modal client/Flash SDK wheels under `vendor/`, including the
generated API protocol. Credentials and generated run artifacts are excluded.

If you already have the repository, update this branch instead of cloning:

```bash
git fetch origin
git switch main
git pull --ff-only
source .venv-rubrics/bin/activate
python -m pip install -r standard_eval/requirements-v2.txt \
  vendor/main-c387fb16a280c7452c64536e70aa7a9b33f43af9/*.whl
```

The optional archive remains available through
`python -m standard_eval.handoff --output response-rubric-suite.tar.gz`;
it records content hashes in `handoff-manifest.json`.

## Use the existing modal-labs/bok deployment

Authenticate Modal using a profile with access to `modal-labs/bok`. The shared
judge worker and published eval already exist there. Use this branch's current
version; the worker supplies the GLM endpoint's proxy credential. No OpenAI or
Anthropic key is needed. For an authenticated agent,
create its target Secret in `bok`:

```bash
modal secret create agent-target --env bok API_KEY="$AGENT_API_KEY"
```

Copy `standard_eval/example-agent-run.json` to `agent-run.json`. Keep its explicit
`judges.glm` configuration, which pins the managed endpoint, model, revision and
request alias. Set a unique
`run_id` and the `target.model` ID accepted by your endpoint. Set revision/mode
controls when known. The seed derives from the question key and the platform trial index, matching
the same trial across models. Select trials with `--trials 5` (the default),
or use `--scope smoke` for two questions with one trial each. Configuration
files omit `repeats`; legacy configs remain accepted by the default runner.
The default sends the fixed seed; use
`sampling.seed_mode="record_only"` if the endpoint does not support seeds.
An agent wrapper can ignore sampling fields it does not use. Reset conversation
and per-question agent memory on each request so answers are independent.

```bash
cp standard_eval/example-agent-run.json agent-run.json

python -m standard_eval.suite_manage verify
python -m standard_eval.suite_manage plan --config agent-run.json

python -m standard_eval.suite_manage run \
  --config agent-run.json --run-dir runs/my-agent \
  --target-url https://your-agent.example/v1 \
  --target-secret agent-target --wait
```

This first audits a two-question pilot, then submits **one full Flash job**.
The full job reuses the pilot captures and grades. Add `--scope smoke` to run
only the pilot. Omit `--target-secret` for an unauthenticated endpoint.
The default is `--concurrency 16`; choose a limit for your agent's capacity.

```bash
python -m standard_eval.suite_manage status --run-dir runs/my-agent
python -m standard_eval.suite_manage export --run-dir runs/my-agent
python -m standard_eval.suite_manage resume --run-dir runs/my-agent --wait
```

The returned URL is the single full run to share. Exports include
`full-rollouts.csv` (one answer and four score columns per row), `full-report.json`,
`full-summary.csv` and `full-responses-and-judgments.jsonl`.
Scores exclude unscored outcomes. Resume reuses completed captures and grades;
uncertain calls are never silently repeated. Use a new run ID for fresh samples.

## Published release and checkout revisions

Runs use the published v2 release's dataset and worker. A newer local rubric
edit does not change that evaluation or require a redeployment to use it.
`verify` reports `local_worker_matches=false` when the checkout is ahead; the
runner then uses the release's parameter pins and exports its own trial tables.
The pilot still runs before a full job. Those runs retain `*-results.json`,
`*-rollouts.csv`, and an outcome-count audit in `*-report.json`.
`resume` follows the existing handle; unresolved frozen-release outcomes require
inspection before a recovery is submitted. Existing explicit dataset IDs must
match the selected release.

`setup` deploys the checkout's rubric revision and publishes a new v2 release.
It retains the guard against replacing a worker while old jobs are active.

## Deploy in another workspace

Authenticate Modal with a profile for that workspace. Create a managed dedicated
GLM-5.3 Endpoint and a proxy-token Secret in the same environment:

```bash
export STANDARD_EVAL_ENVIRONMENT=bok
export STANDARD_EVAL_GLM_SECRET=response-rubric-judge

# Run once if this environment does not yet exist:
modal environment create bok

modal endpoint create --env bok --name glm53-rubric-judge \
  --model modal-labs/GLM-5.3-NVFP4 --routing-region us-east

modal endpoint info --env bok glm53-rubric-judge --json

# GLM_JUDGE_API_KEY is a Modal proxy token scoped to this environment:
# join its token ID and secret with a period, wk-<id>.ws-<secret>.
modal secret create response-rubric-judge --env bok \
  GLM_JUDGE_API_KEY="$GLM_JUDGE_API_KEY"

python -m standard_eval.suite_manage setup
```

Keep both variables set for subsequent commands. In `agent-run.json`, update
`judges.glm.endpoint_url` to your endpoint's `service_url` plus `/v1`,
`request_model` to its `model_name`, and `revision` to the returned revision.
Keep `judges.glm.model` set to `modal-labs/GLM-5.3-NVFP4`.
You may choose another
environment name; use it in the variable and the Modal commands. The deployment
forwards these settings into the worker image. GLM is the only default judge;
the worker does not require an OpenAI/Anthropic Secret or an Opus budget service.

Setup preserves the four standalone evals and publishes the single suite. It
verifies all 1,016 question task keys and the worker build, and refuses to replace a worker
while suite jobs are live. Then create the target Secret and use the run commands
above in your chosen environment.

## Agent HTTP contract

The private v2 release uses Flash contract 6. The manager's target flags populate
the named `agent_target` inference parameter, including only an existing Modal
Secret reference. The trial obtains its authenticated connection from
`ctx.params.agent_target.connection()`. Direct SDK submissions must provide that
parameter; legacy SDK `--target-url`/`--target-secret` flags are no longer used.

Use a public HTTPS endpoint reachable from Modal. The URL is the prefix before
`/chat/completions`. Each request contains
one system message and the current user question, plus `model`, `temperature`,
`top_p`, `max_tokens` (or configured `max_completion_tokens`), `n=1`, `stream=false`
and, by default, `seed`. Endpoint-specific mode parameters are optional.

Return an OpenAI-compatible response:

```json
{"id":"agent-response-id","model":"my-agent","choices":[{"index":0,"message":{"role":"assistant","content":"The agent's final answer"},"finish_reason":"stop"}]}
```

An agent may use tools internally. Put its final user-facing answer in
`message.content`. Separate `reasoning_content`/`reasoning` fields are retained
but excluded from grading. Requests and raw replies are recorded for provenance;
target credential values stay in the trial's HTTP headers.

## Validation

The private v2 release contains all 1,016 frozen questions. The matched
[four-question comparison](https://modal.com/evaluations/modal-labs/bok/jb-wrrwD0cjnBeZbawvU5ALaW)
ran five trials per question. Every seed, generation identity and rubric score
matched v1 exactly. The four card standard errors were 1.83–2.52 times wider,
as expected when questions are the sampling unit. The standard-deviation card
also matched an independent calculation. The machine-readable proof is
`trials-v2-validation.json`; [TRIALS_V2.md](TRIALS_V2.md) has the detailed results.

V1 is archived. The default `standard_eval.suite_manage` command submits v2;
existing v1 jobs retain their original releases. Tests cover grouping, stable
trial seeds, default submissions, rubric isolation, recovery, and portable SDK
installation. Run the pilot against your agent before the full benchmark.
`SLACK_MESSAGE.md` contains copyable coworker instructions.
