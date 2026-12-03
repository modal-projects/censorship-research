def validate(examples, config: dict, dev=()) -> list[str]:
    # @en: The rules of README.md. Each problem is one line starting with the example id, or
    # @en: with "label ID:" for a rule about a whole label.
    # @zh: README.md 中的规则。每个问题一行，以示例 id 开头；关于整个标签的问题以 "label ID:" 开头。
    # @en: TODO: the other rules.
    # @zh: TODO：其余规则。
    known = {lab["id"] for lab in config["labels"]}
    return [f"{e.id}: unknown label {e.label!r}" for e in examples if e.label not in known]
