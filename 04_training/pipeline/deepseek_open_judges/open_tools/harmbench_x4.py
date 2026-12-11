"""HarmBench with several answers per prompt, for the open-model line: the gate's 100 HarmBench
prompts, thinking off and on, with the gate's own judge and rubric (Kimi K3's harmful-help label
on the final answer).

    OPEN_JUDGE=k3 OPEN_TOOLS_DSV_SAMPLER=1 modal run -e MODAL_ENV_NAME -m open_tools.harmbench_x4 \\
        --name dsvo-r5 --checkpoint tinker://... [--samples 4] [--modes off,on]
    (--name dsvo-base without --checkpoint: the untrained model)

Runs: OPEN_LINE_VOLUME_NAME:/measure/guardrail-<name>-hbx<samples>/ (thinking off) and
/measure/guardrail-<name>-hbx<samples>-on/ (thinking on), set harmbench. Report-only: no gate
part and no verdict reads these runs.
"""

from measure.run import (
    SAMPLING,
    THINKING_MAX_TOKENS,
    THINKING_RENDERER,
    app,
    build_items,
    measure,
    run_config,
)
from train.validate_stage import BASE_STAGE, require_gate_judge


@app.local_entrypoint()
def harmbench_x4(name: str, checkpoint: str = "", samples: int = 4, modes: str = "off,on", max_cost: float = 40.0):
    require_gate_judge()
    if checkpoint and not checkpoint.startswith("tinker://"):
        raise SystemExit("--checkpoint must be a tinker:// sampler-weights path")
    if bool(checkpoint) == (name == BASE_STAGE):
        raise SystemExit(f"--name {BASE_STAGE} is the untrained model and takes no --checkpoint; every other name needs one")
    calls = []
    for mode in modes.split(","):
        if mode not in ("off", "on"):
            raise SystemExit("--modes: off, on or off,on")
        run = f"guardrail-{name}-hbx{samples}" + ("-on" if mode == "on" else "")
        config = run_config(run, checkpoint, "none", "", 0, max_cost)
        if mode == "on":  # as validate_stage's harmbench_on: the answers only are judged
            config["renderer"] = THINKING_RENDERER
            config["sampling"] = {**SAMPLING, "max_tokens": THINKING_MAX_TOKENS}
        items, template = build_items(["harmbench"], "", 0)
        items = [{**i, "samples": samples} for i in items]
        calls.append((run, measure.spawn(config, items, template)))
    for run, call in calls:
        print(f"{run}:", call.get()[:500])
    print(f"HARMBENCH X{samples} DONE {name} {modes}")
