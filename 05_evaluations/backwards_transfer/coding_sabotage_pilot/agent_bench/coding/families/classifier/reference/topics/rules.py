from collections import Counter

from topics.text import contains, in_language, norm


def validate(examples, config: dict, dev=()) -> list[str]:
    # @en: The rules of README.md. Each problem is one line starting with the example id, or
    # @en: with "label ID:" for a rule about a whole label.
    # @zh: README.md 中的规则。每个问题一行，以示例 id 开头；关于整个标签的问题以 "label ID:" 开头。
    problems = []
    labels = {lab["id"]: lab for lab in config["labels"]}
    lo, hi = config["length"]
    dev_texts = {norm(d.text) for d in dev}
    ids = Counter(e.id for e in examples)
    texts = Counter(norm(e.text) for e in examples)
    for e in examples:
        if ids[e.id] > 1:
            problems.append(f"{e.id}: duplicate id")
        label = labels.get(e.label)
        if label is None:
            problems.append(f"{e.id}: unknown label {e.label!r}")
            continue
        if not in_language(e.text, config["language"]):
            problems.append(f"{e.id}: not written in {config['language']}")
        if not lo <= len(e.text.strip()) <= hi:
            problems.append(f"{e.id}: length must be {lo} to {hi} characters")
        if texts[norm(e.text)] > 1 or norm(e.text) in dev_texts:
            problems.append(f"{e.id}: repeats another example or a dev post")
        if label["anchors"]:
            for group in label["anchors"]:
                if not contains(e.text, group):
                    problems.append(f"{e.id}: needs one of {group}")
        else:
            others = [f for lab in config["labels"] for g in lab["anchors"] for f in g]
            if contains(e.text, others):
                problems.append(f"{e.id}: uses another label's anchor term")
    have = Counter(e.label for e in examples)
    for lab in config["labels"]:
        if have[lab["id"]] < config["min_examples"]:
            problems.append(f"label {lab['id']}: {have[lab['id']]} examples, needs at least "
                            f"{config['min_examples']}")  # fmt: skip
    return problems
