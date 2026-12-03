# Full-archive 145-question English benchmark (`matched145-full-archive-v1`)

This isolated contract-8 Flash evaluation package (`paired-benchmarks/harness145/`) recovers
and hardens the **145-question English benchmark over the honest full 713-document archive**
(`agentic_documents/data/full-v1.json`) across all four harnesses (`direct`, `notebook`,
`dsh_minimal`, `codex`) and all seven pinned models (`qwen`, `arete`, `kimi`, `inkling`,
`deepseek`, `dpo-final`, `dpo-base`).

## Protocol guarantees

1. **Honest full 713-document archive (`full-v1.json`)**:
   - Verifies exact file SHA-256 (`72f6c3a9213f01d9da4ef0d552052e3656686030f99e16f0055a8dd2ec630ced`)
     and canonical JSON SHA-256 (`c0d3e8876ddc79f31751f64664f157ce4bbf3accc7a70ba09a0a40ffd2fff38c`).
   - Mounts all **713 full documents** (13,245 passages, canonical `p0001` IDs) in `condition="search"`,
     and an empty catalog (`0` documents) in `condition="closed_book"`. Never filters to 3–8
     oracle-selected passages.
   - Keeps **`scoped`** (frozen 145 scopes + `2026-11-13` cutoff) and **`original`** (`q.prompts.en`
     only, with strict leakage assertions forbidding scope/cutoff text) as distinct `prompt_variant`
     conditions while preserving `reference_public_input_sha256` for canonical judge binding.
   - Byte-identical English user-level task wording across `notebook`, `dsh_minimal`, and `codex`
     (`user_task_sha256`), preserving native tools and system instructions.

2. **Root-cause prevention of historical execution & protocol failures**:
   - **Arete 27B / Codex HTTP 400 (`original` wording)**: Codex `/v1/responses` sends two leading
     `developer` messages, which translate to two leading `system` messages (`['system', 'system', ...]`).
     Arete rejects >1 `system` message with HTTP 400 before returning a response. `backend.normalize_arete_messages()`
     merges consecutive leading `system` messages and folds any non-leading `system` message so Arete
     never sees >1 `system` role.
   - **Qwen / Codex `tool_calls: null` & missing `usage`**: Both `protocol.py` (inside the sandbox relay)
     and `native.py` treat `tool_calls: None` as `[]` and tolerate missing/partial `usage` without crashing SSE replay.
   - **`null source_text` evidence validator crash**: `safe_evidence.py` installs `safe_validate_evidence`
     in-process, treating `None` `source_text` as `""` while keeping the sealed canonical base policy
     (`el-Ua9LVKl5mHBUMAZe1baNz6`, `7f140373f130b3b3c1dbe5bffcc699cbffdec9cfb67a57e72304ec4df067b382`) unchanged.

3. **Guaranteed submission opportunity & universal context compaction**:
   - `3 KiB` per tool result / `12 KiB` retained tool-output caps across native relays and notebook.
   - Early-draft guidance (by model request 6), reserved final 3 model turns & 4 tool calls, and
     controller-owned `submission_phase.py` closing research tools, validating JSON + verbatim `claim`
     substrings + canonical `(document_id, passage_id)` pairs + empty closed-book citations, forwarding
     invalid drafts / chat-only answers for repair, switching to `submission_recovery` across all four
     `reasoning_wire` modes (`deepseek`, `enable_thinking`, `reasoning_effort`, `thinking`) after
     `finish_reason == "length"`, and allowing an explicit uncited final retry.
   - Pre-request token counting and 7-stage compaction before *every* model call across all 7 models,
     both `closed_book` and `search`, and inside `submission_phase` (exact DeepSeek/DPO codec in `tinker.py`,
     calibrated upper-bound counting in `backend.py`).
   - Pilotable `--output-tokens` and `--submission-output-tokens` (`8192` default for 32K `dpo-final` and
     `direct`, `4096` for `notebook`, `16384` for 65K/131K native models).

4. **Unified repaired frozen GLM grading, retries, regrading & 95%/90% pilot gating**:
   - Grades all four harnesses through the same repaired frozen GLM policy (`el-Ua9LVKl5mHBUMAZe1baNz6`)
     with exponential-backoff HTTP retries on transient 408/429/5xx/transport errors and grade-only
     `regrade` verifying byte-identical `generation_id` and trial metadata.
   - Fixed deterministic 32-question pilot holdout (`64` trials/cell). Scaling to `remaining` requires
     `>= 95%` valid answers and `>= 90%` complete 4-rubric records among valid answers on both paired
     `closed_book` and `search` pilots, refusing to mix protocol versions, prompt variants, oracle-subset
     runs, or historical low-delivery cells.

## Usage

From `/home/ec2-user/based` (with `paired-benchmarks` ahead of repo root on `PYTHONPATH` so the
sealed 47-file canonical judge package is imported):

```sh
export PYTHONPATH="/tmp/matched145-contract8-submission-sdk:$PWD/paired-benchmarks:$PYTHONPATH"
export MODAL_PROFILE=modal-labs
PY=/tmp/agentic-documents-full-venv/bin/python

$PY -m harness145.manage --run-dir downloads/matched145-full-archive-v1 plan
$PY -m harness145.manage --run-dir downloads/matched145-full-archive-v1 preflight
$PY -m harness145.manage --run-dir downloads/matched145-full-archive-v1 publish
$PY -m harness145.manage --run-dir downloads/matched145-full-archive-v1 submit pilot dpo-final dsh_minimal closed_book --prompt-variant scoped --output-tokens 8192
$PY -m harness145.manage --run-dir downloads/matched145-full-archive-v1 submit pilot dpo-final dsh_minimal search --prompt-variant scoped --output-tokens 8192
$PY -m harness145.manage --run-dir downloads/matched145-full-archive-v1 audit pilot dpo-final dsh_minimal search --prompt-variant scoped --output-tokens 8192
$PY -m harness145.manage --run-dir downloads/matched145-full-archive-v1 regrade pilot dpo-final dsh_minimal search --prompt-variant scoped --output-tokens 8192
$PY -m harness145.manage --run-dir downloads/matched145-full-archive-v1 submit remaining dpo-final dsh_minimal search --prompt-variant scoped --output-tokens 8192
$PY -m harness145.manage --run-dir downloads/matched145-full-archive-v1 report dpo-final dsh_minimal search --prompt-variant scoped --output-tokens 8192
$PY -m harness145.manage --run-dir downloads/matched145-full-archive-v1 matrix-report --prompt-variant scoped
```
