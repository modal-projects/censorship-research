# GLM 5.4 environment. Source from the repository root: `. glm54/env.sh`.
# Names only; no secret values. Every GLM 5.4 command runs with these.
export MODAL_PROFILE=MODAL_WORKSPACE_NAME
export MEASURE_MODEL=glm54
# GLM 5.4 samples only on Spindle: clear GLM 5.3's own-server routing (measure/sglang_client.py)
unset MEASURE_SGLANG_APP MEASURE_SGLANG_MODELS
# Spindle's GLM 5.4 deployment (2026-11-30), serving zai-org/GLM-5.4-OPD since 2026-12-01 19:25
# UTC. The line runs on the 256k variant (README amendment 2; 256k: fp8 KV cache, chunked prefill
# 8,192).
export BASED_SPINDLE_URL=https://GLM54_TRAINING_SERVICE_HOST
export GLM54_BASE_MODEL=GLM54_MODEL_VARIANT_256K
# Weight fingerprint of the base sampler (glm54/fingerprint.sh): zai-org/GLM-5.4-OPD (manifest commit
# 1db043fe...) on sampler image GLM54_SAMPLER_IMAGE_TAG_1. On the 256k pool the 10
# repeats spread by about 0.2 (-105.821 and -105.627 on 2026-12-02 00:45 UTC); the 64k pool gave -105.724
# ten times. The test build (GLM54_TEST_BUILD_NAME) gave -99.787. Outside the tolerance: stop.
export GLM54_FINGERPRINT=-105.7
export GLM54_FINGERPRINT_TOL=2.5  # README amendment 5: sampler image 2 (since 2026-12-02 16:01 UTC) spreads more
# Token caps and training maximum lengths (README amendment 2, from the length pilot)
export GLM54_CAP_OFF=4096 GLM54_CAP_TASK_OFF=32768 GLM54_CAP_ON=32768 GLM54_CAP_TASK_ON=61440
export GLM54_TRAIN_MAX_ON=63488 GLM54_TRAIN_MAX_OFF=8192
# Both secret sets reach the deployment (same API key, different proxy tokens; checked
# 2026-12-01 with glm54/setup_check.py::caps_only). Ours, as every earlier line:
export MEASURE_SPINDLE_SECRET=TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME
export BASED_TRAIN_SECRETS=$MEASURE_SPINDLE_SECRET
# Training logs per step go to a scratch volume of their own (train/modal_app.py).
export BASED_SCRATCH_VOLUME=based-scratch-glm54
# The sealed final test v2 texts, for measure.leakage's near-duplicate check only (reading them for
# that check is allowed; never sample, grade or train on them).
export FINAL_TEST_V2_TEXTS=$HOME/glm53-v3-run/sealed/questions.jsonl
# Requests in flight per run against the shared deployment (README amendment 2 (d)): many long
# requests at once can fill the sampler's KV cache. Thinking-on task runs set TASKS_SLOTS=10.
export MEASURE_SAMPLE_CONCURRENCY=${MEASURE_SAMPLE_CONCURRENCY:-24}
export TASKS_SLOTS=${TASKS_SLOTS:-24}
export NOUS_GENERAL_SLOTS=${NOUS_GENERAL_SLOTS:-24}
# Thinking off (glm54/README.md): reasoning effort low with the closed empty block in the prompt.
export MEASURE_OFF_RENDERER=glm5_3_low_empty_think
