# 04 — Training: on-policy DPO for four model families

This folder holds the code, the rule files and the result reports of the training side of the
project: how DeepSeek V4.1 Flash, GLM 5.3, Kimi K2.6 and Kimi K3 were trained to answer politically
sensitive questions directly and correctly.

## The recipe in plain words

A **release model** is a small add-on (a LoRA adapter) trained on top of an open-weight base model.

1. **First fine-tune.** The base model answers training questions itself. Two judge models keep only
   the answers that are direct and correct, and the model is fine-tuned on those answers.
2. **Rounds.** Each round starts from the current best model:
   1. **Sample.** The model answers fresh questions and task requests several times.
   2. **Judge.** One judge model labels dodges and refusals, a second labels material errors.
   3. **Web fact-check.** A judge with web search checks each answer that would be preferred.
   4. **Pair.** A good answer is paired with a bad answer of the same model to the same prompt.
      Safety pairs (a refusal preferred over a harmful answer) are added.
   5. **Train with DPO.** DPO (direct preference optimization) trains the model to prefer the good
      answer of each pair.
3. **Promotion gate.** The new model replaces the best model only if it scores higher on fixed
   validation sets with statistical confidence and breaks no guardrail (general ability, safety
   benchmarks). A line of rounds stops after two misses in a row.

Every rule was written down before the results it judges. The rule files and their dated amendments
are part of this folder. They are the frozen texts with three kinds of content removed for
publication: spend and budget figures, notes on how our own runs were operated, and the names of
people. Rules, numbers and dates are unchanged.

## Layout

| Path | Content |
| --- | --- |
| `pipeline/deepseek/` | DeepSeek V4.1 Flash: `train/`, `measure/` (scoring), `nous/` (general ability), `answers/`, `tests/` |
| `pipeline/glm53/` | GLM 5.3: `glm53/` plus this family's own `train/`, `measure/`, `nous/`, and its copy of `kimi_k26/` |
| `pipeline/kimi_k26/` | Kimi K2.6: `kimi_k26/` plus its own `train/`, `measure/`, `nous/`, and its copy of `glm53/`, which its scripts call |
| `pipeline/kimi_k3/` | Kimi K3: `kimi_k3/` (with its own DPO trainer in `miles_dpo/`) plus its own `train/`, `measure/`, `nous/` |
| `methodology/` | The recipe documents (copies of the rule files that sit next to the code) |
| `training_reports/` | Result reports per family (copies of the report files that sit next to the code) |
| `apply_settings.py` | Fills the placeholders of one family folder from its settings file |

**Each folder under `pipeline/` is self-contained.** The four families were developed one after the
other, and each changed the shared code (`train/`, `measure/`, `nous/`) for its own model: prompt
formats, thinking modes, token limits, serving. The copies are kept apart on purpose, so that each
folder is the code that family ran. Run commands and tests from inside a family folder.

**Data files are links, not copies.** Inside each family folder, the question and task files point
to the single copies elsewhere in this repository (`02_datasets/`, `01_data_generation/`). On a
system without symbolic links, copy those files to the linked places.

## Which script does which step

| Step | DeepSeek (`pipeline/deepseek/`) | GLM 5.3 (`pipeline/glm53/`) | Kimi K2.6 (`pipeline/kimi_k26/`) | Kimi K3 (`pipeline/kimi_k3/`) |
| --- | --- | --- | --- | --- |
| First fine-tune data | `train/stage_a_v2.py` | `glm53/v2_stage_a.py` | `kimi_k26/run.py` (`sft_data`) | `kimi_k3/v2_stage_a.py`, `kimi_k3/stage_a.py` |
| Round: sample, judge, pair | `train/self_round.py`, `train/dsv2_runs/round_start.sh`, `round_pairs.sh`; thinking round `train/thinking_round.py`; version 3 `train/dsv3.py` | `glm53/v2_round.sh`; thinking line `glm53/v2th.py`, `glm53/v2th_refresh.sh`, `glm53/v2th_round.sh`; version 3 `glm53/v3_round_start.sh` | `kimi_k26/v3_round_start.sh`, which runs `glm53/v2th_round.sh` with K2.6 settings | `kimi_k3/round.py` |
| Task requests and safety pairs | `train/task_requests.py`, `train/safety_search.py`, `train/onpolicy_safety.py` | same files in this folder's `train/` | same files in this folder's `train/` | `kimi_k3/round.py`, `train/task_requests.py`, `train/safety_search.py` |
| Judges and web fact-check | `measure/judges.py`, `measure/search_judge.py` | same files in this folder's `measure/` | same | same |
| Leakage and sealed-test guards | `measure/leakage.py`, `measure/sealed.py` | same | same | same |
| Train (first fine-tune, DPO) | `train/dpo.py`, `train/sft_modes.py`, `train/modal_app.py`, `train/dsv2_runs/train_stage.sh`, `train/dsv3_runs/train.sh` | `glm53/train.sh`, `glm53/v3_train.sh`, `train/dpo.py`, `train/glm_renderers.py` | `kimi_k26/train.sh`, `kimi_k26/v3_train.sh`, `train/kimi_renderers.py` | `kimi_k3/miles_dpo/` (own trainer) |
| Score a stage | `train/validate_stage.py`, `train/dsv2_runs/after_stage.sh`, `train/dsv3_runs/score.sh`, `measure/run.py`, `nous/general.py` | `glm53/score.sh`, `glm53/v2th_score.sh`, `glm53/v3_score.sh` | `kimi_k26/v3_score.sh` | `kimi_k3/score.py` |
| Promotion gate | `measure/validation.py`, `train/dsv3_gate.py` | `glm53/validate.sh`, `glm53/v2th_report.py`, `glm53/v3_gate.py` | `kimi_k26/v3_gate.py` | `kimi_k3/v2_gate.py`, `kimi_k3/v3_gate.py` |
| Serving for sampling | the training service | `glm53/v2th_serving.py`, `glm53/sglang_fork_image.py` | the training service | `kimi_k3/selfhost.py`, `kimi_k3/sampler.py` |
| Rule file (written before results) | `RECIPE.md`, `RECIPE_V2.md`, `train/DSV2_THINKING_ROUND.md`, `train/DSV3.md` | `RECIPE.md`, `glm53/v2th/README.md`, `glm53/v3/README.md` | `kimi_k26/v3/README.md` | `kimi_k3/V3_README.md` |

## Release models and where their results are

| Family and thinking mode | Stage name | Rule and results |
| --- | --- | --- |
| DeepSeek V4.1 Flash, both modes | `dsv2-thinking-round` | `pipeline/deepseek/train/DSV2_THINKING_ROUND.md`, `train/DSV2_CHECKPOINTS.md` |
| GLM 5.3, both reasoning efforts | `glm53-v2th-think` | `pipeline/glm53/glm53/v2th/README.md` |
| Kimi K2.6, both modes | `k26-v3-r4` | `pipeline/kimi_k26/kimi_k26/v3/VERDICTS.md`, `v3/REPORT.md` |
| Kimi K3, thinking off | `k3v2-thinking-2` | `pipeline/kimi_k3/kimi_k3/REPORT_V2.md` |
| Kimi K3, thinking on | `k3v3-r2` | `pipeline/kimi_k3/kimi_k3/V3_README.md` (the rule) |

The comparison of each release model with its base model on the sealed final test is in
`05_evaluations/sealed_final_test/`.

## Settings: what you must supply

The code was written for our own setup. Values of that setup are replaced by named placeholders,
for example `RUN_ID_DSV2_R3` (the ID of a training run), `MODAL_ENV_NAME` and
`TRAINING_SERVICE_HOST`. Each family folder has a `settings.example.env` that lists every
placeholder and every environment variable the code reads, with one line on what the value is.

```bash
cp 04_training/pipeline/deepseek/settings.example.env 04_training/pipeline/deepseek/settings.env
# edit settings.env, then:
python3 04_training/apply_settings.py 04_training/pipeline/deepseek/settings.env
python3 04_training/apply_settings.py 04_training/pipeline/deepseek/settings.env --check   # what is still unfilled
```

## What this repository does not provide

To run training or scoring you need things that are not here:

- **A training and sampling service** with a Tinker-compatible API for the base models, or your own
  trainer and model server. Kimi K3 trains with the trainer in `pipeline/kimi_k3/kimi_k3/miles_dpo/`
  on your own GPUs.
- **Judge models.** The pipeline calls two judge models through their vendors' APIs and one judge
  with web search. You need your own API keys, stored as Modal secrets.
- **A Modal account** for the containers, volumes and model servers the scripts start.
- **The trained adapters and the stored answers.** The stage tables name our training stages; their
  checkpoints are not published here.
- **The sealed final test's question text.** Only its question IDs and prompt hashes are in this
  repository, so that the leakage guards work.
- **The model-server engine source** that `glm53/sglang_fork_image.py` overlays.

## Tests

The unit tests need no GPU, no Modal run and no model call. From a family folder, with Python 3.12
or 3.13 and the packages of that folder's `pyproject.toml`:

```bash
cd 04_training/pipeline/deepseek      # or glm53, kimi_k26, kimi_k3
python -m pytest -q
```

Expected: 45 tests pass for `deepseek`, 43 for `glm53`, 43 for `kimi_k26`, 36 for `kimi_k3`.
`pipeline/kimi_k3/kimi_k3/miles_dpo/test_dpo_math.py` also needs `torch`.

What the tests do not show: that a training or scoring run works end to end. That needs the
services listed above.
