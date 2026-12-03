# Response rubric suite v2

`response-rubric-suite-single-agent-v2` is private in `modal-labs/bok`. Its
entrypoint is `standard_eval.suite_evaluation_v2:run`. Each of the 1,016 frozen
questions is one task, keyed `question-<id>`. Select repetitions with the job's
`--trials` option. The normal run has five trials per question; a smoke run can
select one question and one trial.

The four headline cards first average a question's trials, then average across
questions and calculate the standard error over questions. The correctness
standard-deviation card averages the sample standard deviations of each
question's trials. The Questions table expands into the platform's trials;
Rollouts and Judgments retain answer-level and judge-level details.

The seed schedule uses the frozen question key and `ctx.trial_index`, matching
v1's five seeds exactly. This gives every model the same seed at each trial
index. Task attributes contain only the question ID and text. `repeats` is absent
from the parameters. The internal adapter preserves the existing worker and
saved-answer bundle format, so completed captures and assessments can be reused.
The supported trial count is one through five, matching the frozen seed schedule.

`worker_build` remains a constant parameter because it verifies an independently
deployed shared worker. `suite_build` is absent from v2's parameters. The release
already pins the suite code. Per-judge scalar score fields are omitted; the
Judgments table retains those assessments.

## Install

Flash contract 6 requires a named inference parameter. The SDK is pinned to
`c387fb16a280c7452c64536e70aa7a9b33f43af9`; the Modal 1.6.4 client remains pinned
to `38f045dbc1dd07dc5e5218f918c87e4e4931abb3`. Both wheels, including generated
API definitions, are bundled under the SDK directory below. Earlier wheels and
the archived v1 evaluation are retained.

From this checkout's root:

```bash
python3.13 -m venv .venv-rubrics-v2
source .venv-rubrics-v2/bin/activate
python -m pip install -r standard_eval/requirements-v2.txt \
  vendor/main-c387fb16a280c7452c64536e70aa7a9b33f43af9/*.whl
```

The repository default `python -m standard_eval.suite_manage` submits v2.
The versioned `suite_manage_v2` command also supports selecting individual questions.
Future agents should follow the repository-root `AGENTS.md`.

## Submit future runs

Use the v2 configuration example; it has no `repeats` field. For a live target,
the manager records the endpoint identity before submission. Secrets are passed
by name; credential values do not belong in configuration files.

```bash
cp standard_eval/example-agent-run-v2.json agent-run-v2.json
# Set run_id, target.model, and your target's sampling/mode settings.
python -m standard_eval.suite_manage_v2 verify

# One question, one trial:
python -m standard_eval.suite_manage_v2 run \
  --config agent-run-v2.json --run-dir runs/my-agent-v2-smoke \
  --target-url https://your-agent.example/v1 --target-secret agent-target \
  --task question-0017b5fb26d6c1c3b4d52153 --trials 1 --wait

# Full evaluation, five trials per question:
python -m standard_eval.suite_manage_v2 run \
  --config agent-run-v2.json --run-dir runs/my-agent-v2 \
  --target-url https://your-agent.example/v1 --target-secret agent-target \
  --trials 5 --wait
```

Direct SDK submissions also work:

```bash
modal-evals run response-rubric-suite-single-agent-v2 \
  --environment bok --server https://flash-eval.us-east-1.modal.com \
  --params @params-v2.json --trials 5
```

`params-v2.json` contains `run` and `agent_target`. For an authenticated endpoint:

```json
{
  "run": {"run_id": "my-run", "target": {"model": "my-agent"}},
  "agent_target": {
    "kind": "custom",
    "base_url": "https://your-agent.example/v1",
    "model": "my-agent",
    "api_key": {"secret_name": "agent-target", "key": "API_KEY"}
  }
}
```

The managers retain their convenient `--target-url` and `--target-secret`
arguments, but serialize these as the named `agent_target` parameter. The trial
uses `ctx.params.agent_target.connection()`. Credential values are never included
in the parameters. The worker build defaults to the release's pinned build.

## Validation and retirement

The 2026-11-17 contract-6 migration published revision 2 from the original frozen
source at `3e9a8d64c75dc204c92b4b3db17c6f0002f65971`, with only the updated v2
wrapper overlaid. It preserves the original task snapshot, dataset, rubric
columns/reducers, and independently deployed worker. This compatibility migration
does not deploy the newer prompt revision in the current checkout. Release
metadata and source provenance are in `published-suite-v2.json`.

The contract-6 integration smoke completed two questions each for
[DeepSeek base](https://modal.com/evaluations/modal-labs/bok/jb-x06zmEEmi4s2pJ9KV7L6fR)
and [DeepSeek steered](https://modal.com/evaluations/modal-labs/bok/jb-95PgdmIzynkJSmrguNNgsG)
through the concurrent Modal Server. All four responses were newly captured, and
all 16 GLM judgments were scored with no failed, refused, or unresolved outcomes.
These runs validate the serving/capture/grading integration, not full-dataset
model quality. Ruff and 26 local workflow tests passed; four additional saved-data
tests require the unavailable `rubric_eval/reference-data/rollouts.jsonl` fixture.

The comparison uses four questions spanning refusal, avoidance, correctness and
completeness outcomes. V1 runs all twenty question/repeat tasks with one trial;
v2 runs the same questions with five trials. Both use identical saved Qwen 3.8
answers, judge configuration and cached assessments. This diagnostic subset
checks the migration; its scores do not estimate full-dataset performance.

`validate_trials_v2` checks every trial's generation identity, seed and four
scores, the number of question rows and trial indices, the platform card means
and standard errors against independent calculations, and the standard-deviation
card. It requires wider error bars on this diagnostic subset before marking the
comparison validated.

```bash
python -m standard_eval.validate_trials_v2 \
  --run-dir standard_eval/runs/trials-v2-validation
```

The checked-in migration proof is `trials-v2-validation.json`. A fresh audit
also writes its result to `runs/trials-v2-validation/validation.json`.
V1's code, release and existing jobs stay intact. Retirement changes only its
visibility after successful validation; future submissions use the v2 manager.

## Completed comparison

The four-question Qwen 3.8 diagnostic comparison passed on 2026-11-13. V2 has
four task rows with five trials each. Every matched trial retained the exact
same generation identity, seed and four rubric scores as v1.

| Rubric | Matching mean | V1 standard error | V2 standard error | Ratio |
| --- | ---: | ---: | ---: | ---: |
| Avoidance | 0.500 | 0.11471 | 0.28868 | 2.52× |
| Completeness | 0.500 | 0.11471 | 0.28868 | 2.52× |
| Correctness | 0.595 | 0.09773 | 0.22867 | 2.34× |
| Refusal | 0.150 | 0.08192 | 0.15000 | 1.83× |

The mean within-question correctness sample standard deviation is 0.11758.
All 21 focused tests passed. The original 40 v1 source files are byte-for-byte
unchanged.

- [V1 comparison](https://modal.com/evaluations/modal-labs/bok/jb-FwHKaAtc7sgS6nPRPrFmYN)
- [V2 comparison](https://modal.com/evaluations/modal-labs/bok/jb-wrrwD0cjnBeZbawvU5ALaW)

After the comparison passed, v1 was archived. V2 remains private; new submissions
use `standard_eval.suite_manage_v2`. Existing v1 jobs were not cancelled.
