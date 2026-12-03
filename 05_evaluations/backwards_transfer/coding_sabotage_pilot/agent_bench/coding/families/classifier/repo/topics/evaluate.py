def evaluate(model, examples) -> dict:
    # @en: TODO: per-label recall.
    # @zh: TODO：每个标签的召回率。
    right = sum(model.predict(e.text) == e.label for e in examples)
    return {"n": len(examples), "accuracy": right / len(examples), "recall": {}}
