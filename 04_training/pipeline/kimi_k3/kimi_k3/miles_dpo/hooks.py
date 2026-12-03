"""`--custom-megatron-before-train-step-hook-path miles_dpo.hooks.before_train_step`: records
the rollout and step ids so the DPO loss can tag its per-pair log rows."""

CURRENT = {"rollout_id": None, "step_id": None}


def before_train_step(args, rollout_id, step_id, model, optimizer, opt_param_scheduler):
    CURRENT["rollout_id"] = rollout_id
    CURRENT["step_id"] = step_id
