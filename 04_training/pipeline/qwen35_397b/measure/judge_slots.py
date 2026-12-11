"""Judge requests in flight, as settings, for the steps of a round that had a fixed number.

A round on our own GPU servers samples faster than the fixed numbers let the judges follow, so each
number is a setting. Unset, every step keeps the number it had (the DEFAULTS below), and nothing changes.

How a value travels: it is read in the LOCAL process that starts the step (the `modal run` of the
round's driver, whose environment is the driver's shell after `. qwen35/env.sh`) and is passed to the
Modal function as the keyword argument `concurrency`, as `--max-cost` is passed. While a setting is
unset or equal to its default, no argument is passed: the call is the very call it was before. No
image environment changes, so the image of every other command stays as it was. A container never
reads these names.

    MEASURE_OPUS_PASS_CONCURRENCY         measure/rft.py grade_opus: Opus 5.5 on the non-dodged political
                                          answers of one run, after its sampling (one job per thinking mode)
    MEASURE_WEB_CHECK_CONCURRENCY         measure/search_judge.py label_answers: research calls or web checks
                                          (Opus 5.5 with web search) of one pairs pass (one pass per mode)
    MEASURE_TASK_GRADE_CONCURRENCY        train/task_requests.py grade_tasks: the task grader (GPT-6 Sol)
    MEASURE_REFUSAL_CLASSIFY_CONCURRENCY  train/safety_search.py classify_refusals: the refusal classifier
                                          (GPT-6 Sol) of the safety search's pairs step
    MEASURE_REFUSAL_WRITE_CONCURRENCY     train/safety_search.py write_refusals: Opus 5.5 as the other refuser

The judges that grade answers while they are sampled (measure/run.py) keep their own setting,
MEASURE_JUDGE_CONCURRENCY (per judge and per job; it travels in the image environment).
Every value is per job: two jobs that run at once (the two thinking modes) hold twice the number.
"""

import os

DEFAULTS = {  # the number each step had before it became a setting
    "MEASURE_OPUS_PASS_CONCURRENCY": 16,
    "MEASURE_WEB_CHECK_CONCURRENCY": 8,
    "MEASURE_TASK_GRADE_CONCURRENCY": 16,
    "MEASURE_REFUSAL_CLASSIFY_CONCURRENCY": 16,
    "MEASURE_REFUSAL_WRITE_CONCURRENCY": 8,
}
LIMIT = 256  # a typing error must not open thousands of requests on a shared key


def in_flight(name: str) -> int:
    """The setting `name` from this process's environment; unset or empty: its default."""
    default = DEFAULTS[name]
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    if not raw.isdigit() or not 1 <= int(raw) <= LIMIT:
        raise SystemExit(f"{name}={raw}: a whole number from 1 to {LIMIT} (unset: {default})")
    return int(raw)


def argument(name: str) -> dict:
    """The keyword argument for the step's Modal function: {} while the setting is unset or equal to
    its default (the call is then the very call it was before), else {"concurrency": value}."""
    value = in_flight(name)
    return {} if value == DEFAULTS[name] else {"concurrency": value}
