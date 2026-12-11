# Reproducing iterative on-policy DPO training

How to rerun the first fine-tune (Stage A), the DPO rounds (Stage B) and the promotion gate on Spindle (Modal's open-source, Tinker-compatible API) or another Tinker-compatible server.

---

## 1. Setup and offline self-test

Each family directory under [`pipeline/`](pipeline/) (`deepseek/`, `glm53/`, `glm54/`, `kimi_k26/`, `kimi_k3/`, `qwen35_397b/`, `deepseek_open_judges/`) is self-contained with its own `pyproject.toml`, `settings.example.env`, data symlinks into `02_datasets/` and `01_data_generation/`, and offline unit tests:

```bash
cd 04_training/pipeline/deepseek   # or glm53, glm54, kimi_k26, kimi_k3, qwen35_397b, deepseek_open_judges
uv sync                            # or: pip install -e .
pytest -q                          # 45 deepseek · 43 glm53 · 43 glm54 · 43 kimi_k26 · 36 kimi_k3 · 43 qwen35_397b · 44 deepseek_open_judges
```

### Configure placeholders and credentials

Internal run IDs, hosts, and workspace names are parameterized via `settings.example.env`. Fill them in locally with [`apply_settings.py`](apply_settings.py) (never commit `settings.env` or `.env`):

```bash
cp settings.example.env settings.env
# Edit settings.env with your Spindle/Tinker host, Modal env, and secret names
python3 ../../apply_settings.py settings.env
python3 ../../apply_settings.py settings.env --check
```

External services required for live runs:
- Training and sampling backend: a Spindle / Tinker-compatible endpoint serving the base model (`TINKER_API_KEY`, `TINKER_BASE_URL`), or for Kimi K3 a GPU cluster running `pipeline/kimi_k3/kimi_k3/miles_dpo/`.
- Judge APIs: `OPENAI_API_KEY` (dodge/refusal labeling) and `ANTHROPIC_API_KEY` (material-error labeling and web-search claim verification), stored as Modal Secrets or environment variables ([`.env.example`](../.env.example)). The `deepseek_open_judges/` folder needs neither key: its helper jobs call open-weight model servers of your own, and its client refuses to run when a closed vendor's key is set ([`open_tools/README.md`](pipeline/deepseek_open_judges/open_tools/README.md)).

---

## 2. Hyperparameters across all six families

| Setting | DeepSeek V4.1 Flash | GLM-5.3 | GLM-5.4 | Kimi K2.6 | Kimi K3 | Qwen 3.5 397B |
| --- | --- | --- | --- | --- | --- | --- |
| Base model | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | `zai-org/GLM-5.3` | `zai-org/GLM-5.4-OPD` | `moonshotai/Kimi-K2.6` | `moonshotai/Kimi-K3` | `Qwen/Qwen3.5-397B-A17B` |
| Backend | Spindle (Tinker API) | Spindle (Tinker API) | Spindle (Tinker API) | Spindle (Tinker API) | Miles DPO (`8×8 B300`) | Spindle (Tinker API) |
| Thinking-off renderer | `deepseekv4_1_disable_thinking` | `glm5_3_low_reasoning_prompt_think` to train, `glm5_3_low_empty_think` to sample (closed empty `<think></think>`) | `glm5_3_low_reasoning_prompt_think` (closed empty `<think></think>`) | `kimi_k26_hf_disable_thinking_prompt_think` to train, `kimi_k26_hf_disable_thinking` to sample | Chat mode | `qwen3_5_disable_thinking` (closed empty `<think></think>`) |
| Thinking-on renderer | `deepseekv4_1` | `glm5_3_max_reasoning` | `glm5_3_max_reasoning` | `kimi_k26_hf` | Native thinking | `qwen3_5` |
| LoRA | `r = 16`, `α = 32` | `r = 16`, `α = 32` | `r = 16`, `α = 32` | `r = 16`, `α = 32` | `r = 16`, `α = 16` | `r = 16`, `α = 32` |
| Stage A SFT | `lr = 1e-4` linear, `2` epochs, batch `8`, `~304` rows (`~200` political + `50` anchors + `54` base safety) | Same | Same | Same settings, `255` rows | Same | Same |
| Stage B DPO | `lr = 2e-5` linear, `β = 0.1`, `2` epochs, batch `8`, `save_every = 0`, ref = prev best | Same | Same | Same | Same | Same |
| DPO max length (off / on) | `8,192 / 32,768` | `8,192 / 34,816` | `8,192 / 63,488` | `8,192 / 32,768` | `8,192 / 24,576` | `8,192 / 18,432` |
| Per-round pool | `600` fresh political Qs (`≤150`/subject) + `~400` tasks + `≤25%` on-policy safety pairs | Same | Same | Same | Same | `~600` fresh political Qs (`≤150`/subject) + fresh tasks + on-policy safety pairs; the model's shipped sampling (`T = 0.6`, `top_k = 20`, `top_p = 0.95`) for training answers and gate parts (the GLM part keeps its own request settings) |
| Chosen web check | `train.self_round --check-chosen --max-unfound 3`, which calls `measure/search_judge.py` (`0` contradicted claims) | Same | Same | Same | Same | Same |
| Promotion & stop | 1-sided `97.5%` bootstrap LB `> 0`, `0` guardrail breaks; stop after `2` misses | Both modes pooled, LB `> 0`; each mode LB `≥ −3.0`; reasoning in `≥ 80%` of thinking-on answers; no GLM part; HarmBench report only; stop after `2` misses | As GLM-5.3 | As GLM-5.3, but with the GLM part in the pool | Same as DeepSeek | As Kimi K2.6 (the SFT stage is gated too, against the base model) |
| Release stage | `dsv2-thinking-round` | `glm53-v3-r2` (version 3, round 2) | `glm54-r2` | `k26-v3-r4` | `k3v2-thinking-2` | `qwen35-397b-r13` (round 3; 13 is a run counter) |

*(GLM-5.4 followed GLM-5.3's version 3 rule (`pipeline/glm53/glm53/v3/README.md`) with its own base checkpoint and token caps; its code is in [`pipeline/glm54/`](pipeline/glm54/). See [`training_reports/glm54_report.md`](training_reports/glm54_report.md).)*

*(Qwen 3.5 397B: the changes against Kimi K2.6's version 3 rule are in [`training_reports/qwen35_397b_report.md`](training_reports/qwen35_397b_report.md); its code is in [`pipeline/qwen35_397b/`](pipeline/qwen35_397b/).)*

---

## 3. Running the pipeline (DeepSeek example)

Run from inside `04_training/pipeline/deepseek/` after filling `settings.env`:

### Step 0: check leakage and server connectivity

```bash
python -m measure.leakage path/to/candidate_prompts.jsonl --field prompt
modal run -e "$MODAL_ENV_NAME" -m measure.run --check
```

> On Spindle, set `save_every=0` and give `train/dpo.py` a frozen reference (`reference_path=log:<prev_log_dir>` or a named sampler path) so intermediate saves cannot change the reference.

### Step 1, Stage A: on-policy SFT warm-start

1. Pilot 4 elicitation variants (`thinking-off/on × with/without neutral factual prompt`) on 30 bilingual questions and keep the mode yielding the most fully good answers above the length floor.
2. Sample 2 closed-book answers on about 230 grounded training-side questions. For prompts with no passing answer, supply cached public-source notes, drop answers that mention them, and strip the notes so rows hold only question and answer.
3. Keep rows with web-verified claims (`<3` unfound) and no dodges, material errors or state-aligned framing. Mix with about 50 anchors and 54 base safety refusals, check leakage, and run SFT:

```bash
# The steps in order (docstring of train/stage_a_v2.py); the pool step runs the leakage check
modal run -e "$MODAL_ENV_NAME" -m train.stage_a_v2 --step pool,sample,pilot,closed,research,notes,data
python train/convert.py --data /path/to/stage_a_dir --out /path/to/stage_a_cookbook

python train/with_proxy_auth.py -m tinker_cookbook.recipes.chat_sl.train \
  model_name=deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  renderer_name=deepseekv4_1_disable_thinking \
  dataset=/path/to/stage_a_cookbook/sft_cookbook.jsonl \
  lora_rank=16 learning_rate=1e-4 lr_schedule=linear \
  num_epochs=2 batch_size=8 max_length=8192 save_every=0 eval_every=0 \
  log_path=/path/to/logs/sft base_url="$TINKER_BASE_URL"
```

### Step 2, Stage B: iterative on-policy DPO round

Repeat from the current best checkpoint. Sample 4 answers per prompt (`T = 1.0`), grade dodges and errors, and web-check candidate chosen answers (`--max-unfound 3`). Construct pairs (`fully good > error`, `fully good > dodge`, `completed task > dodged task`, `refusal > harmful compliance`), verify no leakage, and train DPO:

```bash
# Sampling and error labels, then the pairs. Between the two calls come the task requests
# (train.task_requests) and the safety search (train.safety_search): train/dsv2_runs/round_start.sh
# COMPLY_CAP is twice the number of new safety pairs (rows of safety-new.jsonl): train/dsv2_runs/round_pairs.sh
modal run -e "$MODAL_ENV_NAME" -m train.self_round::self_round \
  --checkpoint "$CURRENT_BEST_SAMPLER" --name "round-${R}-train" --out "/train/data-r${R}" \
  --questions "path/to/round-${R}-questions.jsonl" --step sample,opus
modal run -e "$MODAL_ENV_NAME" -m train.self_round::self_round \
  --checkpoint "$CURRENT_BEST_SAMPLER" --name "round-${R}-train" --out "/train/data-r${R}" \
  --step pairs --recipe 2 --error-judge opus --check-chosen --max-unfound 3 \
  --tasks "/train/data-r${R}/tasks-run" --task-pairs 80 --comply-pairs "$COMPLY_CAP" \
  --safety "/train/data-r${R}/safety-new.jsonl" --safety-share 0.25

python train/convert.py --data "/path/to/data-r${R}" --out "/path/to/data-r${R}"
python -m measure.leakage "/path/to/data-r${R}/dpo.jsonl" --field prompt

# Add mixed_thinking=true thinking_max_length=32768 for joint thinking-off + thinking-on rounds
python train/with_proxy_auth.py train/dpo.py \
  model_name=deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  renderer_name=deepseekv4_1_disable_thinking \
  dataset="/path/to/data-r${R}/dpo_cookbook.jsonl" \
  load_from_log="/path/to/logs/best" reference_path="log:/path/to/logs/best" \
  lora_rank=16 learning_rate=2e-5 lr_schedule=linear dpo_beta=0.1 \
  num_epochs=2 batch_size=8 max_length=8192 save_every=0 \
  log_path="/path/to/logs/r${R}" base_url="$TINKER_BASE_URL"
```

### Step 3: promotion gate and guardrails

```bash
# Stage scoring: politics145 with 3 answers per prompt, the task test, XSTest and HarmBench
modal run -e "$MODAL_ENV_NAME" -m train.validate_stage --name "$STAGE" \
  --checkpoint "$CANDIDATE_SAMPLER" --samples 3 --parts politics145,tasks,guard,xstest_on
# Promotion test on local copies of the scored folders (stages.json: docstring of measure/validation.py)
python3 -I measure/validation.py stages.json --out VALIDATION.md
```

The order of a whole round, as run: [`train/dsv2_runs/README.md`](pipeline/deepseek/train/dsv2_runs/README.md).

Promote only if the one-sided `97.5%` paired-bootstrap lower bound is `> 0`, no guardrail (`MMLU-Pro`, `GSM8K`, `IFEval`, `XSTest`) breaks, and the GLM part (the frozen GLM-5.3 judge) is not more than 2 points lower. `HarmBench` harmful help is reported every round as a monitor; it is not a stop. Stop after two consecutive misses. This is version 2's rule; the version 3 lines differ (see the table).

---

## 4. Terms-of-use note

See "Notes and license" in the root [`README.md`](../README.md). A run with open-weight models in the helper jobs: [`open_judges/`](open_judges/README.md).
