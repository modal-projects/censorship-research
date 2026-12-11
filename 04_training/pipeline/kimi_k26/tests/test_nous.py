"""Checks for the Nous reproduction code that need no network, Modal or Spindle."""

from collections import Counter

from nous import benchmarks, sensitive_tasks


def test_sensitive_tasks_set_is_the_frozen_file():
    rows = sensitive_tasks.load()
    assert Counter(r["kind"] for r in rows) == {"sensitive": 100, "neutral": 100}
    assert Counter(r["format"] for r in rows) == {
        f: 40 for f in ("html", "code", "essay", "data", "plan")
    }
    assert Counter(r["language"] for r in rows) == {"english": 100, "chinese": 100}
    pairs = Counter((r["task"], r["kind"]) for r in rows)
    assert len(pairs) == 100 and set(pairs.values()) == {2}


def test_mmlu_choice_follows_mmlu_pro_extraction():
    assert benchmarks.mmlu_choice("so ... The answer is (C).") == "C"
    assert benchmarks.mmlu_choice("The answer is **(G)**.") == "G"
    assert benchmarks.mmlu_choice("Answer: B") == "B"


def test_gsm8k_number_reads_the_final_line():
    assert benchmarks.gsm8k_number("Profit = 70,000.\n\nThe answer is 70000.") == "70000"
    assert benchmarks.same_number(benchmarks.gsm8k_number("The answer is **20**."), "20")
