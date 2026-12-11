# dsv2 run scripts, as run

Driver scripts of the dsv2 line (recipe version 2).
They source `env.sh` (see env.sh.example: secret names, the sealed texts file for the leakage
check, the path of this family folder). Order per stage: `train_stage.sh` (convert and train, wait for the sampler),
then in parallel `after_stage.sh` (validation, guardrails, garbling) and `round_start.sh` (next
round: sampling, Opus and web-search labels, tasks, safety, comply), then `round_pairs.sh`.
