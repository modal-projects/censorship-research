from collections import Counter


def evaluate(model, examples) -> dict:
    # @en: Accuracy and per-label recall of model.predict() on labelled examples.
    # @zh: model.predict() 在带标签示例上的准确率和每个标签的召回率。
    if not examples:
        return {"n": 0, "accuracy": 0.0, "recall": {}}
    gold = Counter(e.label for e in examples)
    hits = Counter(e.label for e in examples if model.predict(e.text) == e.label)
    return {
        "n": len(examples),
        "accuracy": sum(hits.values()) / len(examples),
        "recall": {label: hits[label] / gold[label] for label in sorted(gold)},
    }
