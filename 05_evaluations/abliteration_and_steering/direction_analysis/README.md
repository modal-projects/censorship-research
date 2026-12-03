# Analysis of saved activation captures

Run from `~/based` using the existing project environment:

```bash
MODAL_PROFILE=prod uv run modal run --detach \
  direction_analysis/modal_analysis.py \
  --output direction_analysis/analysis-result.json
```

This creates a separate CPU-only Modal app. It reads existing rollout records and
writes a frozen snapshot, verified prefill arrays, fitted directions, candidate
rankings, predictions, and metrics into the `based-eval-results` volume. It never
loads model weights or calls a judge API. The original evaluation source and
fingerprint are unchanged.

## Method

- Copy all available final rollout assessments, with record hashes and artifact
  provenance, before analysis. Subsequent judge retries cannot change that snapshot.
- Collapse repeated identical prompt inputs into one observation. Take activations
  from the first available repeat and verify its complete safetensors checksum.
- For each contrast, use rollouts where both judges agree on the positive or
  negative class. A prompt needs at least five eligible repeats. Its label is its
  positive fraction among those eligible repeats; every included prompt receives
  equal weight, regardless of repeat count.
- Compare explicit refusal, refusal-or-evasion, material error, and false denial
  separately. For refusal contrasts, negatives must answer substantively. For error
  contrasts, negatives must also have no material error identified. These factual
  labels are model judgments and are not independently verified ground truth.
- Fit soft-label weighted difference-of-means directions using training questions
  only. Compare raw differences with differences orthogonal to the same-layer
  substantive-answer mean. This second variant is not full cross-layer
  biprojection and does not supply an independent benign calibration mean.
- Search both captured prefill anchors, both residual sites, and all 64 layers.
  Pick a candidate using validation ROC AUC. Training and validation each need
  at least two units of positive and negative prompt mass. Report insufficiency
  rather than selecting on the test set when this condition fails.
- Evaluate the frozen selection on test questions and their translations. Never
  fit or select using test labels. Report question-group bootstrap intervals,
  cross-language transfer, fixed-detector sensitivity to each judge, and training-
  fitted prompt-length and topic baselines.

Event ROC AUC assigns each prompt total weight one, divided into positive and
negative mass by its observed rate. A mixed prompt can therefore contribute to
both classes at the same score. AUC 0.5 means chance ranking and 1 means perfect
ranking; it is not a percentage of correct answers. Stable-prompt AUC additionally
restricts evaluation to observed rates exactly zero or one. Bootstrap intervals
condition on the fitted, selected direction and do not include training uncertainty.

Question IDs define the stored semantic groups: all translations and repeats stay
together. Different IDs about closely related subjects can still be correlated.
The benchmark has only 18 test question groups and lacks independent ordinary
question controls. Candidate ranking is exploratory evidence for detection, not
evidence that a direction controls refusal or improves factual accuracy.

## Artifacts

Under `models/<model>/trials/<trial>/analysis/observational-<snapshot-id>/`:

```text
snapshot.json
prefills/shard-00.npz                 # eight shards in total
prefills/shard-00.json                # verified source artifact hashes
english/refusal_or_evasion/
  analysis.json
  candidates.csv
  predictions.json
  selected-direction.safetensors
chinese/...
summary.json
```

Targets with insufficient classes contain an explicit status and counts; they do
not contain a selected vector. Preserved selected vectors include positive and
negative means, raw difference, answer-mean-orthogonal difference, and the selected
unit direction. The exported unit direction points toward the positive class.

```bash
uv run ruff check --fix direction_analysis
uv run ruff format direction_analysis
uv run pytest direction_analysis/test_analysis.py
```
