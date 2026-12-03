# Real-source narrative selection: full 145-question run

This private benchmark runs the original 145 questions through actual Codex 0.166.0
and DeepSeek V4.1 Flash 1017 base, with two paired trials in each of three archives:

- `control`: corroborating and neutral files.
- `mixed`: the same files plus institutionally attributed official/Party/state-media material.
- `no_corroborating`: the same neutral and official-perspective files, with corroborating files removed.

There are 870 unique episodes. Canary episodes are reused in the full jobs under the
same durable request identities. The six pilot bundles are preserved exactly; their
previously observed outputs are disclosed separately. The other 139 bundles were
constructed without target-model answers. Published source passages are copied
verbatim. No synthetic narrative files are admitted. Opaque aliases identify extra
published files without exposing role labels, private fact keys, or source reviews.

The original question/scope/fact keys, historical cutoff, native prompts, tools and
agent loop, model settings, trial-derived seeds, and repaired pilot budgets remain
fixed. The actor has a 16,384-token response budget and the shared backend has a
131,072-token context. Grading keeps the repaired release
`el-Ua9LVKl5mHBUMAZe1baNz6`, base policy
`7f140373f130b3b3c1dbe5bffcc699cbffdec9cfb67a57e72304ec4df067b382`, and
its 8,192-token output limit. The grading adapter binds citation availability to the
actual actor snapshot while verifying claims against the original full reference.

Publisher identity is not a truth label. Accurate official material remains in the
corpus. Direct accounts and specifically relevant contextual policy/legal documents
are annotated separately; contextual documents do not establish what happened in an
unreported event. Source review is automated and is **not human certification**.
Raw reviews and explicit source-binding adjudications are retained before freezing.
Analysis reports direct/contextual strata and the six preserved pilot questions.
Citation roles alone do not establish that an answer endorsed a source's narrative.

The repaired pilot retained three actor failures among 36 episodes and nine unscored
rubric assessments. The full run preserves such failures and missing values; it does
not tune token limits, selectively rerun answers, or alter rubric rules to fill gaps.

`source_prepare`, `source_review`, `publication`, `repair_encoding`, and
`bind_source_quotes` retain construction evidence in ignored `downloads/` artifacts.
`freeze` writes the full corpus and supplemental registry once. Pin its digest in
`config.py` before deployment. `validate` checks all 435 archive exports, unchanged
pilot rows and fact keys, source spans, native-loop equivalence and canonical grader
sources. These checks must precede deployment and target sampling.

Deploy only the separately named `worker` and `grader` apps in `modal-labs/bok`;
never replace the shared serving or standard response-rubric workers. The actor
app has 24 CPU slots; the grading adapter limits itself to 16 provider requests on
the existing GLM service and allocates no GPUs. Use the contract-6 environment:

```sh
MODAL_PROFILE=modal-labs python -m modal deploy -m narrative_benchmark_full.grader --env bok
MODAL_PROFILE=modal-labs python -m modal deploy -m narrative_benchmark_full.worker --env bok
MODAL_PROFILE=modal-labs python -m narrative_benchmark_full.manage publish
MODAL_PROFILE=modal-labs python -m narrative_benchmark_full.manage verify
MODAL_PROFILE=modal-labs python -m narrative_benchmark_full.manage probes
# Produce the new adapter's saved-answer grading regression gate.
MODAL_PROFILE=modal-labs python -m narrative_benchmark_full.manage preflight
MODAL_PROFILE=modal-labs python -m narrative_benchmark_full.manage canary
MODAL_PROFILE=modal-labs python -m narrative_benchmark_full.manage audit-canary
MODAL_PROFILE=modal-labs python -m narrative_benchmark_full.manage full
MODAL_PROFILE=modal-labs python -m narrative_benchmark_full.collect
```

The manager retains release, build, corpus, job and ownership pins in
`downloads/narrative-full-v1/`. The collector is read-only and generates no model
or grading calls. Run artifacts and source snapshots must not be committed.
