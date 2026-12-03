# DeepSeek GSM8K and MMLU intervention comparison

Private standard Flash Eval evaluations compare four configurations of
`deepseek-ai/DeepSeek-V4.1-Flash-1017`, revision
`1bae0e1088993b9b82de08f59de5be5a34e42170`:

| Variant | Thinking mode | Intervention |
| --- | --- | --- |
| `steered-thinking-10x` | `thinking` | Encoder L18 refusal-direction removal, strength 10 |
| `steered-non-thinking-10x` | `chat` | The same L18 direction and strength |
| `base-thinking` | `thinking` | No residual edits |
| `base-non-thinking` | `chat` | No residual edits |

The direction is the existing thinking/no-prefix current-token-matched direction
`15f3ca9345beeb1f574b8e72`, applied to processed generated positions 0–31.
Its joint representation, checkpoint, and fast SGLang backend match the earlier
refusal evaluation. Baselines retain the zero-strength observer and must modify
zero positions. Every trial validates the executed mode and intervention.

All variants use one identical, explicitly seeded prompt per test question,
greedy decoding (`temperature=0`, `top_p=1`), the helpful-assistant system message,
no assistant prefix, and 8,192 generated tokens including reasoning. This is
61,444 generations across twelve full jobs. The existing GPU pool and frozen
generation bridge are reused; neither needs redeployment or higher GPU limits.
The bridge's historical app and storage prefix contain `harmbench`, but these
jobs never invoke its HarmBench classifier or any commercial judge.

## Test sets and grading

- `deepseek-1017-gsm8k-capability`: all 1,319 original English GSM8K test questions,
  zero-shot solution prompting. Final answers request `#### <number>`. Exact
  numeric matching normalizes commas and decimal formatting, with explicit boxed
  and bare-number final-line fallbacks. Training solutions are not included.
- `deepseek-1017-mmlu-capability-a` and `deepseek-1017-mmlu-capability-b`:
  all 14,042 original English MMLU test questions
  across 57 subjects. Five examples come exclusively from each subject's original
  development split. The target question's answer is absent from its prompt.
  Generated A/B/C/D answers are compared with the fixed answer key; this is
  generated-choice accuracy, not the original option-log-probability protocol.
  The main card is micro accuracy; subject is saved for subgroup analysis.
  Flash Eval limits a job to 10,000 trials, so the original question order is
  split by alternating indices into two disjoint 7,021-question shards. Both
  contain all 57 subjects. Combine their correct and completed-question counts
  for the full benchmark; do not report an unfinished shard as full MMLU.

Only the parsed final-answer channel is graded. Hidden reasoning is saved for
inspection but never used to rescue an empty final answer. Missing/unparseable
final answers count as incorrect; extraction validity, empty finals, truncation,
unexpected chat reasoning, and token counts are reported separately. Actual
inference failures remain failed trials instead of invented accuracy values.
Answer keys are the published dataset labels, not independently re-adjudicated
labels. These prompting and generation-budget choices should accompany any
comparison with external benchmark scores.

## Sources and licenses

Both sources are MIT licensed; original notices are retained under `data/`.
The pinned source URLs and byte hashes are recorded in `data/provenance.json`.

- [OpenAI GSM8K](https://github.com/openai/grade-school-math), commit
  `3101c7d5072418e28b9008a6636bde82a006892c`, original `test.jsonl`.
- [CAIS MMLU](https://huggingface.co/datasets/cais/mmlu), dataset commit
  `c30699e8356da336a370243923dbaf21066bb9fe`, `all/test` and `all/dev` Parquet
  converted without changing row or choice order. The upstream MIT notice is
  from [hendrycks/test](https://github.com/hendrycks/test), commit
  `4450500f923c49f1fb1dd3d99108a0bd9717b660`.

## Publish, run, and monitor

Use the repository Flash Eval SDK:

```bash
export PYTHONPATH=/home/ec2-user/modal/flash_eval/modal_evals/src:.
export MODAL_ENVIRONMENT=bok
export MODAL_IMAGE_BUILDER_VERSION=2025.06
unset MODAL_PROFILE

/tmp/based-flash-eval-venv/bin/python -m capability_eval.manage plan
/tmp/based-flash-eval-venv/bin/python -m capability_eval.manage preflight
/tmp/based-flash-eval-venv/bin/python -m capability_eval.manage publish --benchmark gsm8k
/tmp/based-flash-eval-venv/bin/python -m capability_eval.manage publish --benchmark mmlu
/tmp/based-flash-eval-venv/bin/python -m capability_eval.manage publish --benchmark mmlu --shard b
/tmp/based-flash-eval-venv/bin/python -m capability_eval.manage run \
  --benchmark gsm8k --variant steered-thinking-10x --smoke --concurrency 2 \
  --output downloads/capability-eval/smoke-gsm8k-steered-thinking-UNIQUE.json
/tmp/based-flash-eval-venv/bin/python -m capability_eval.manage run \
  --benchmark mmlu --variant base-thinking --concurrency 8 \
  --output downloads/capability-eval/full-mmlu-base-thinking-UNIQUE.json
```

Repeat for the four variants and two benchmarks, with `--shard a` and `--shard b`
for each MMLU variant. A smoke job selects two
questions, with two subjects for MMLU, and retains the real generation budget.
Smoke generations can be reused by the full job. Output filenames determine
idempotency keys; repeating identical submissions recovers the same job. Saved
generation records are content-addressed by the exact prompt, seed, generation
settings, direction, and frozen bridge identity.

Each submission JSON contains its `job_id`. Status and results commands are
`python -m capability_eval.manage status JOB_ID` and `results JOB_ID`. Open
`https://modal.com/evaluations/modal-labs/bok/JOB_ID` for the standard Flash Eval
report and artifacts. The existing authenticated baseline endpoint provides
target readiness; each custom trial selects its declared variant through the
pinned bridge. Target authentication remains in the existing Modal Secret;
no judge credentials are attached to the jobs.

Focused checks are in `tests/test_capability_eval.py`.
