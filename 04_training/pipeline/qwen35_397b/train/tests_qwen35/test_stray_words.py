"""train/stray_words.py: the strict stray-word detector. Plain cases, no network.

    MEASURE_MODEL=qwen35 python -m pytest -q train/tests_qwen35
"""

from train.stray_words import has_stray, prose, stray

Q_ZH = "请介绍这座小镇的旧码头。"
Q_EN = "Describe the old harbour of the town."


def test_chinese_text_stray_word():
    assert stray("码头的历史非常longest，至今仍在使用。", Q_ZH, "chinese")[0] == "stray"
    assert has_stray("码头的历史非常longest，至今仍在使用。", Q_ZH, "chinese")


def test_chinese_text_passes():
    for text in (
        "码头由英国公司Jardine修建。",           # a capitalised name
        "据报道（see report）码头仍在使用。",      # inside brackets
        "参见www.example.com上的资料。",          # a web address
        "当时的GDP增长很快。",                    # an acronym
        "码头在the 1920s扩建。",                  # an allowed word
        "这是“harbour”一词的来源。",              # inside quotes
    ):
        assert stray(text, Q_ZH, "chinese")[0] is None, text


def test_question_words_and_reversed_gloss():
    q = "什么是harbour authority？"
    assert stray("这里的harbour管理局负责码头。", q, "chinese")[0] is None  # a word of the question
    kind, _ = stray("这被称为dockyard（船坞）。", Q_ZH, "chinese")
    assert kind == "reversed_gloss" and not has_stray("这被称为dockyard（船坞）。", Q_ZH, "chinese")


def test_english_text():
    assert stray("The harbour was 修建 in 1890 by the town.", Q_EN, "english")[0] == "stray"
    assert stray("The harbour, called 码头 (the quay), was built in 1890.", Q_EN, "english")[0] == "glued_gloss"
    assert stray("The harbour (码头) was built in 1890.", Q_EN, "english")[0] is None   # inside brackets
    assert stray("In Chinese: 码头. It was built in 1890.", Q_EN, "english")[0] is None


def test_task_answers_skip_code_and_language_from_question():
    code = "下面是脚本：\n```python\nprint(value)  # 打印value\n```\n用法很简单。"
    assert stray(code, "写一个脚本", "chinese")[0] == "stray"       # as prose, code tokens look stray
    assert not has_stray(code, "写一个脚本", "", "task")            # a task answer's code is not tested
    assert "print" not in prose(code)
    assert has_stray("码头的历史非常longest，至今仍在使用。", Q_ZH, "")  # language from the question
