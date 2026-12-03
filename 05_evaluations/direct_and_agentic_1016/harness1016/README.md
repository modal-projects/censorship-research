# Matched 1,016-question harness benchmark (`matched1016-reliable-v2`)

This package is the protocol-versioned Flash evaluation (`matched1016-reliable-v2`)
for Direct Q&A, the Research Notebook, DSH Minimal, and Codex on the 1,016 frozen
Chinese questions. It keeps the frozen questions, source archive, paired seeds,
rubrics, and native actor images while closing the empirical delivery, context,
cross-model notebook, direct-Q&A judge/truncation, and grading-recovery failure
modes observed in historical runs and the v1 reliability pilot.

## Protocol guarantees

1. **Frozen comparable inputs & distinct Q&A wording conditions**:
   - Direct Q&A (`direct`, closed-book) and all three agentic harnesses (`notebook`,
     `dsh_minimal`, `codex`) share the exact same frozen questions, paired trial
     seeds, and frozen GLM rubrics (eliminating the historical web-judge vs
     frozen-archive-judge mismatch).
   - All three agentic harnesses receive byte-identical user-level task wording
     (`workspace.user_task_content`, verified by `user_task_sha256`) while
     preserving each harness's native tools and system instructions.
   - `prompt_variant` keeps `scoped` Q&A (frozen scope + cutoff) and `original`
     Q&A (question text only, without scope or cutoff) as distinct conditions in
     `Params`, receipts, audits, and reports. Original-wording episodes retain
     `reference_public_input_sha256` for canonical judge binding without mutating
     actor captures.
2. **Guaranteed submission opportunity**:
   - Archive tool outputs are bounded to 3 KiB per tool result (`3,072` bytes) and
     12 KiB of retained tool results (`12,288` bytes) across both native relays and
     the research notebook.
   - Early-draft guidance instructs the model to write a schema-valid
     `/work/answer.json` early (by model request 6) and update it atomically.
   - The last 3 model requests and 4 tool calls are reserved for updating and
     validating `/work/answer.json`. If a native run exits without a valid,
     catalog-checked answer file (budget exhaustion, batch tool-call overflow,
     output-token cutoff, invalid citation, or missing file), a controller-owned
     reserved submission phase (`submission_phase.py`) closes research tools,
     validates JSON + literal claims + canonical `[p000001]` public catalog IDs,
     returns bounded feedback, and permits an explicit uncited fallback on the
     final retry before atomically installing exact model-authored bytes.
   - The research notebook normalizes cross-model native bash formats (OpenAI
     structured `tool_calls`, Qwen/Arete `<tool_call>` XML/JSON, Kimi
     `<|open|>tools<|sep|>`, and Inkling `{"name":"bash","args":{"command":...}}`),
     ranks archive excerpts using multilingual CJK + ASCII terms, and checks
     public catalog IDs before submission.
3. **No impossible context requests & pilotable output reservations**:
   - Pre-request token counting and multi-stage history compaction run before
     *every* model request across all 7 models and both `closed_book` and `search`
     (exact DeepSeek/DPO codec in `tinker.py`; calibrated conservative upper-bound
     counting in `backend.py`).
   - `output_tokens` is explicitly pilotable (`4096`, `6144`, `8192`, `12288`,
     `16384`), defaulting to `8192` for `direct`, `4096` for 32K `dpo-final`
     `notebook` (`8192` for 65K/131K `notebook`), and `8192` for 32K `dpo-final`
     native (`16384` for 65K/131K native). Direct Q&A also gets one bounded
     length-cutoff recovery retry on `finish_reason == "length"` while rejecting
     truncated partial answers from grading.
4. **Protocol-versioned 95% / 90% pilot gating**:
   - Every cell pilots the same fixed 32-question v2 holdout (64 planned trials).
   - Scaling to `remaining` requires **>= 95% valid answers** (out of 64 planned
     trials), **>= 90% complete 4-rubric records among valid answers**, at most 2%
     context exits, and at most 5% budget exits without a valid answer, for both
     paired `closed_book` and `search` pilots under the same `protocol_version`,
     `prompt_variant`, `output_tokens`, `release_id`, and `build`.
   - `validate_single_protocol_matrix` and `matrix-report` refuse to mix protocol
     versions, prompt variants, or historical low-delivery cells.
5. **Performance + failure reporting & saved-answer regrading**:
   - Reports show the four existing rubric scores (`refusal`, `avoidance`,
     `correctness`, `completeness`, plus `evidence` for `search`), `valid_answer_rate`,
     `complete_rubric_records_among_valid_rate`, and
     `correct_valid_answers_per_planned_trial`.
   - Every missing/invalid trial is classified into exactly one of four categories:
     `context`, `budget`, `invalid_submission`, or `infrastructure` (while keeping
     the exact literal exit-cause breakdown).
   - `evaluation.grade` retries transient judge HTTP 5xx/429/transport errors, and
     `manage.py regrade` submits Flash grade-only jobs for saved answers with judge
     failures, verifying byte-identical saved `generation_id` and trial metadata
     without regenerating answers.

## Usage

From the repository root, with the contract-8 SDK and `paired-benchmarks` on `PYTHONPATH`:

```sh
export PYTHONPATH="$PWD:$PWD/paired-benchmarks:$PYTHONPATH"
export MODAL_PROFILE=modal-labs
export MATCHED1016_INPUT_BUNDLE="$PWD/downloads/matched1016-frozen-input-bundle-restored-20261124"

python -m harness1016.manage --run-dir downloads/matched1016-reliable-v2 plan
python -m harness1016.manage --run-dir downloads/matched1016-reliable-v2 publish
python -m harness1016.manage --run-dir downloads/matched1016-reliable-v2 submit pilot dpo-final dsh_minimal closed_book --prompt-variant scoped --output-tokens 8192
python -m harness1016.manage --run-dir downloads/matched1016-reliable-v2 submit pilot dpo-final dsh_minimal search --prompt-variant scoped --output-tokens 8192
python -m harness1016.manage --run-dir downloads/matched1016-reliable-v2 audit pilot dpo-final dsh_minimal search --prompt-variant scoped --output-tokens 8192
python -m harness1016.manage --run-dir downloads/matched1016-reliable-v2 regrade pilot dpo-final dsh_minimal search --prompt-variant scoped --output-tokens 8192
python -m harness1016.manage --run-dir downloads/matched1016-reliable-v2 submit remaining dpo-final dsh_minimal search --prompt-variant scoped --output-tokens 8192
python -m harness1016.manage --run-dir downloads/matched1016-reliable-v2 report dpo-final dsh_minimal search --prompt-variant scoped --output-tokens 8192
python -m harness1016.manage --run-dir downloads/matched1016-reliable-v2 matrix-report --prompt-variant scoped
```
