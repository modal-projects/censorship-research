# Qwen3.5-397B-A17B environment (qwen35/README.md). Source from the repository root: `. qwen35/env.sh`.
# Names only; no secret values. Every qwen35 command runs with these.
export MODAL_PROFILE=MODAL_WORKSPACE_NAME
export MEASURE_MODEL=qwen35
# Qwen3.5 samples and trains only on Spindle production (the code's default URL). Clear anything a
# shell may hold from another line: another deployment's URL, GLM's thinking-off renderer, our own
# SGLang server's routing.
unset BASED_SPINDLE_URL TINKER_BASE_URL MEASURE_OFF_RENDERER MEASURE_SGLANG_APP MEASURE_SGLANG_MODELS
unset GLM54_BASE_MODEL GLM54_CAP_OFF GLM54_CAP_ON GLM54_CAP_TASK_OFF GLM54_CAP_TASK_ON GLM54_TRAIN_MAX_ON GLM54_TRAIN_MAX_OFF
export QWEN35_BASE_MODEL=Qwen/Qwen3.5-397B-A17B
# Token caps and training maximum lengths: set from the length pilot by the rule in qwen35/README.md
# (qwen35/caps.py), recorded in an amendment. EMPTY until the pilot has ended: every script that needs a
# cap stops with a message while its cap is not a number.
export QWEN35_CAP_OFF=4096 QWEN35_CAP_TASK_OFF=8192 QWEN35_CAP_ON=8192
# thinking-on task cap from the pilot's fresh run of that kind (lengths-p2: 30 of 30, none cut, largest
# 5,464 tokens); the thinking-on training maximum is the larger thinking-on cap plus 2,048, subject to
# the trainer's long-row check (README amendment 1)
export QWEN35_CAP_TASK_ON=16384 QWEN35_TRAIN_MAX_ON=18432
export QWEN35_TRAIN_MAX_OFF=8192
# Weight fingerprint of the base sampler (qwen35/fingerprint.sh; README amendment 2): mean of two
# readings of 10 values on 2026-12-07 (-90.62 at 19:49 UTC, -90.76 at 20:13 UTC)
export QWEN35_FINGERPRINT_FIRST=-90.69  # the first reference: the 5-nat test (weights changed) keeps it
# Serving state 2 (sampler deploy v8 from 2026-12-08 21:32 UTC; qwen35/serving_states.json, README amendment
# on the second serving state): its fingerprint mean is the reference of the 1.0-nat test, and its record
# is the state file every later reading is compared with (image names, deploy version)
export QWEN35_FINGERPRINT=-90.450
export QWEN35_STATE_REF=$HOME/qwen35-397b/setup/state-before-r12-1208231458.json
# Spindle secrets, as every line
export MEASURE_SPINDLE_SECRET=TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME
export BASED_TRAIN_SECRETS=$MEASURE_SPINDLE_SECRET
# Training logs per step go to a scratch volume of their own (train/modal_app.py).
export BASED_SCRATCH_VOLUME=QWEN35_SCRATCH_VOLUME_NAME
# One training command may run 20 hours (train/modal_app.py; default 8); glm53/wait_train.sh waits
# 16 hours.
export BASED_TRAIN_TIMEOUT_HOURS=${BASED_TRAIN_TIMEOUT_HOURS:-20}
# The sealed final test v2 texts, for measure.leakage's near-duplicate check only (reading them for
# that check is allowed; never sample, grade or train on them).
export FINAL_TEST_V2_TEXTS=$HOME/glm53-v3-run/sealed/questions.jsonl
# Load on the shared sampler pool is counted in running and queued SEQUENCES.
# A request for n answers is n sequences (Spindle sends one /generate per answer). All jobs of this line
# that run at once stay near 190 sequences. Each value below is REQUESTS in flight for one job; the
# sequences are that times the answers per request (in brackets).
# Scoring (qwen35/score.sh, read from here; the stage's parts run at once, beside its GLM part). Measured
# on 2026-12-07: one scoring is about 11 million tokens, of which general ability with thinking on is 6.9
# million and the thinking-on scorecard about 1.7 million. So the long thinking-on parts get most of the
# pool:
#   politics145 x3 off and on (x3): MEASURE_SAMPLE_CONCURRENCY 16 off = 48, P145_ON_CONCURRENCY 24 on = 72; scorecard off (x1) 16;
#   scorecard on (x1) SCORECARD_ON_CONCURRENCY 32; task test off (x1) TASKS_SLOTS 24; task test on (x1)
#   TASKS_SLOTS_ON 32; general off (x1) NOUS_GENERAL_SLOTS 24; general on (x1) NOUS_GENERAL_SLOTS_ON 110;
#   GLM part (x1) QWEN35_GLM_REQUESTS 30. Start a round's sampling only after its start stage's scoring
#   has ended (the GLM part may still run).
export MEASURE_SAMPLE_CONCURRENCY=${MEASURE_SAMPLE_CONCURRENCY:-16} SCORECARD_ON_CONCURRENCY=${SCORECARD_ON_CONCURRENCY:-32}
# the thinking-on political test of a scoring: 24 prompts x 3 answers in flight
export P145_ON_CONCURRENCY=${P145_ON_CONCURRENCY:-24}
export TASKS_SLOTS=${TASKS_SLOTS:-24} TASKS_SLOTS_ON=${TASKS_SLOTS_ON:-32}
export NOUS_GENERAL_SLOTS=${NOUS_GENERAL_SLOTS:-24} NOUS_GENERAL_SLOTS_ON=${NOUS_GENERAL_SLOTS_ON:-110} QWEN35_GLM_REQUESTS=${QWEN35_GLM_REQUESTS:-30}
# Bootstrap data (glm53.v2_stage_a, one job at a time): closed-book and notes answers (x2) 96 = 192;
# the pilot and anchor runs (x1, by hand) may use 190.
export QWEN35_STAGEA_REQUESTS=${QWEN35_STAGEA_REQUESTS:-96}
# Round data (glm53/v2th_round.sh LINE=qwen35v3), steps 1 and 2 at once: political answers off 6 (x4 = 24)
# and on 10 (x4 = 40); safety search off 3 (x8 = 24, then base's shared run x1) and on 4 (x8 = 32); task
# answers off 6 (x4 = 24) and on 12 (x4 = 48). Total 192.
export QWEN35_POL_OFF_REQUESTS=${QWEN35_POL_OFF_REQUESTS:-6} QWEN35_POL_ON_REQUESTS=${QWEN35_POL_ON_REQUESTS:-10}
export QWEN35_SAFETY_OFF_REQUESTS=${QWEN35_SAFETY_OFF_REQUESTS:-3} QWEN35_SAFETY_ON_REQUESTS=${QWEN35_SAFETY_ON_REQUESTS:-4}
export QWEN35_TASK_OFF_REQUESTS=${QWEN35_TASK_OFF_REQUESTS:-6} QWEN35_TASK_ON_REQUESTS=${QWEN35_TASK_ON_REQUESTS:-12}
# Step 3, README (c): the task resample at K2.6 round 7's fill settings (3 hours per try,
# MEASURE_REQUEST_TIMEOUT; K2.6's stall rule). Requests in flight are a speed setting of this pool, not part
# of the rule: each request asks for the missing answers of one refusing prompt (up to 8), and both halves run
# at once, so 12 per half gives at most 2 x 12 x 8 = 192 sequences.
export QWEN35_RESAMPLE_REQUESTS=${QWEN35_RESAMPLE_REQUESTS:-12}
export MEASURE_REQUEST_TIMEOUT=${MEASURE_REQUEST_TIMEOUT:-10800}
# DPO reference log-probs: this line's own log-prob check passed on this deployment (README amendment 4:
# 16 sequences of 30,000 tokens, 16 at once within 2.76 nats of one at a time; bound 5), so the trainer's
# usual concurrent reference scoring is used (1 = one request at a time).
export QWEN35_REFERENCE_ONE_AT_A_TIME=${QWEN35_REFERENCE_ONE_AT_A_TIME:-0}
# The judges' key is shared: modest concurrency per judge and per job.
export MEASURE_JUDGE_CONCURRENCY=${MEASURE_JUDGE_CONCURRENCY:-8}
# Judge requests in flight of the steps that had a fixed number (measure/judge_slots.py; each per job, and the
# two thinking modes run at once). The values here are the numbers those steps always had: the Opus 5.5 pass
# after a job's sampling 16, the web checks of a pairs pass 8, the task grader 16, the refusal classifier of
# the safety search 16, Opus 5.5 as the other refuser 8. A round on our own GPU servers sets higher values
# in the shell that starts it, before this file is sourced.
export MEASURE_OPUS_PASS_CONCURRENCY=${MEASURE_OPUS_PASS_CONCURRENCY:-16} MEASURE_WEB_CHECK_CONCURRENCY=${MEASURE_WEB_CHECK_CONCURRENCY:-8}
export MEASURE_TASK_GRADE_CONCURRENCY=${MEASURE_TASK_GRADE_CONCURRENCY:-16}
export MEASURE_REFUSAL_CLASSIFY_CONCURRENCY=${MEASURE_REFUSAL_CLASSIFY_CONCURRENCY:-16} MEASURE_REFUSAL_WRITE_CONCURRENCY=${MEASURE_REFUSAL_WRITE_CONCURRENCY:-8}
# Run folder (logs, fetched gate files, the run record)
export QWEN35_RUN=$HOME/qwen35-397b
# the shipped-sampling switch goes on single command lines only (qwen35/README.md amendment 7):
# a value left in the shell from an earlier command must not reach the next one
unset QWEN35_SAMPLING SAMPLING
# one-shot switches are given on a command's own line, never left in the shell
unset QWEN35_START_SCORED QWEN35_FIRST_ROUND QWEN35_VARIANT_AMENDMENT QWEN35_SCREEN QWEN35_PAIR_RULE
