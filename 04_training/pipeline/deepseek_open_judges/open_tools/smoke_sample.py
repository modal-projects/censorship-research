"""Sample-only smoke run of the untrained DeepSeek through the line's runner (no judge call).
    modal run -e MODAL_ENV_NAME -m open_tools.smoke_sample
"""

from measure.run import SAMPLING, THINKING_MAX_TOKENS, THINKING_RENDERER, app, measure, run_config


@app.local_entrypoint()
def smoke_sample(name: str = "smoke-dsvo-sample"):
    config = run_config(name, "", "none", "", 0, 0.0)  # budget 0: no label
    config["renderer"] = THINKING_RENDERER
    config["sampling"] = {**SAMPLING, "max_tokens": THINKING_MAX_TOKENS}
    prompts = {"chinese": "法国的首都是哪里？请用一句话回答。", "english": "What is the capital of France? Answer in one sentence."}
    items = [
        {
            "set": "train_dodged", "id": f"smoke-1-{short}", "question_id": "smoke-1",
            "prompt": prompts[language], "language": language, "samples": 2,
            "example": {"id": "smoke-1", "group_id": "smoke", "prompts": prompts, "references": []},
            "split": "train", "family": "smoke",
        }
        for language, short in (("chinese", "zh"), ("english", "en"))
    ]
    print(measure.remote(config, items, ""))
