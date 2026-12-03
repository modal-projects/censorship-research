"""Judge spend per stage of the GLM-5.3 run, from the cost of every logged judge call on the volume.

    MODAL_PROFILE=modal-labs /home/ec2-user/modal/.venv/bin/python -I glm53/spend.py [dpo2 ...]

Counted: cost_usd of every grade row (GPT-6 Sol, Opus 5.5, the task grader, the web-search judge)
and every refusal-classifier row in the stage's folders, the web checks of chosen answers, and
the web research those checks paid for (measure/search-judge/evidence/<question>.json; research
is cached per question, so a question's research counts once, for the first stage that checked
it, and only when it was researched after this run began, 2026-11-13 18:00 UTC). Not logged (calls
that record no cost): the question-pool classifier, the task-request and comply-request writers,
and the safety search's Opus refusal writer; they are short calls and are listed as not logged.
"""

import json
import sys
from datetime import UTC, datetime

import modal

VOL = modal.Volume.from_name("based-answers", environment_name="bok")
START = datetime(2026, 11, 13, 18, 0, tzinfo=UTC)


def rows(path: str) -> list[dict]:
    try:
        data = b"".join(VOL.read_file(path)).decode()
    except Exception:  # noqa: BLE001 - a missing file costs nothing
        return []
    return [json.loads(x) for x in data.splitlines() if x.strip()]


def folder_cost(prefix: str) -> float:
    total = 0.0
    try:
        entries = VOL.listdir(prefix, recursive=True)
    except Exception:  # noqa: BLE001
        return 0.0
    for e in entries:
        name = e.path.rsplit("/", 1)[-1]
        if name in ("grades.jsonl", "refusals.jsonl"):
            total += sum(r.get("cost_usd") or 0 for r in rows(e.path))
    return total


_FRESH: dict[str, float] | None = None


def fresh_research() -> dict[str, float]:
    """Question id -> research cost, for research written after START (one listing)."""
    global _FRESH
    if _FRESH is None:
        _FRESH = {}
        for e in VOL.listdir("measure/search-judge/evidence"):
            if datetime.fromtimestamp(e.mtime, tz=UTC) >= START:
                q = e.path.rsplit("/", 1)[-1].removesuffix(".json")
                _FRESH[q] = None
    return _FRESH


def research_cost(questions: set[str], paid: set[str]) -> float:
    fresh, total = fresh_research(), 0.0
    for q in sorted((questions - paid) & set(fresh)):
        if fresh[q] is None:
            data = json.loads(b"".join(VOL.read_file(f"measure/search-judge/evidence/{q}.json")))
            fresh[q] = data.get("cost_usd") or 0.0
        total += fresh[q]
    paid.update(questions)
    return total


def checks(path: str) -> tuple[float, set[str]]:
    got = rows(path)
    return sum(c.get("cost_usd") or 0 for c in got), {c["question_id"] for c in got if c["status"] == "completed"}


STAGES = {
    "Setup check and mode pilot": ["measure/glm53-pilot-A", "measure/glm53-pilot-B"],
    "Base scoring": [
        "measure/glm53-base-off", "measure/glm53-base-on", "measure/glm53-base-on32k",
        "measure/search-rescore/glm53-base", "glm53/tasks/base-off", "glm53/tasks/base-on",
        "glm53/task-test/base-off", "glm53/task-test/base-on", "glm53/tasks-long/base-off",
        "glm53/tasks-long/base-on", "glm53/task-test-long/base-off", "glm53/task-test-long/base-on",
    ],
    "Stage A data": [
        "measure/glm53-safety", "measure/glm53-sft-elicit", "measure/glm53-sft-elicit32k",
        "measure/glm53-sft-pool-off",
    ],
}


def scoring(stage: str) -> list[str]:
    return [
        f"measure/glm53-{stage}-off", f"measure/glm53-{stage}-on32k",
        f"measure/search-rescore/glm53-{stage}", f"glm53/tasks-long/{stage}-off",
        f"glm53/tasks-long/{stage}-on", f"glm53/task-test-long/{stage}-off",
        f"glm53/task-test-long/{stage}-on",
    ]


def raw_cost(path: str) -> float:
    """Logged cost of GPT-6 Sol question writing (questions-raw.jsonl rows carry cost_usd)."""
    return sum(r.get("cost_usd") or 0 for r in rows(path))


# (title, folders, chosen-checks file or "", questions-raw file or "")
ROUNDS = [
    ("Round 1 data", ["measure/glm53-dpo1-pool-sft", "glm53/data/dpo1/tasks-run",
                      "measure/glm53-dpo1-safety", "measure/glm53-dpo1-safety-base"],
     "glm53/data/dpo1/chosen-checks.jsonl", ""),
    ("Round 1 scoring", scoring("dpo1"), "", ""),
    ("Round 2 data (excluded)", ["measure/glm53-dpo2-pool-dpo1", "glm53/data/dpo2/tasks-run",
                                 "measure/glm53-dpo2-safety", "measure/glm53-dpo2-safety-base"],
     "glm53/data/dpo2/chosen-checks.jsonl", "glm53/data/dpo2/questions-raw.jsonl"),
    ("Round 2 scoring (excluded)", scoring("dpo2"), "", ""),
    ("Round 3 from round 2, stopped (excluded)",
     ["measure/glm53-dpo3-pool-dpo2", "glm53/data/dpo3-excluded/tasks-run",
      "measure/glm53-dpo3-safety", "measure/glm53-dpo3-safety-base"],
     "", "glm53/data/dpo3-excluded/questions-raw.jsonl"),
    ("Round 2b data", ["measure/glm53-dpo2b-pool-dpo1", "glm53/data/dpo2b/tasks-run"],
     "glm53/data/dpo2b/chosen-checks.jsonl", ""),
    ("Round 2b scoring", scoring("dpo2b"), "", ""),
    ("Round 3 data", ["measure/glm53-dpo3-pool-dpo2b", "glm53/data/dpo3/tasks-run",
                      "measure/glm53-dpo3v-safety", "measure/glm53-dpo3v-safety-base"],
     "glm53/data/dpo3/chosen-checks.jsonl", ""),
    ("Round 3 scoring", scoring("dpo3"), "", ""),
]


def main() -> None:
    paid: set[str] = set()
    table = []
    for name, folders in STAGES.items():
        cost = sum(folder_cost(f) for f in folders)
        extra = ""
        if name == "Base scoring":
            rescore = rows("measure/search-rescore/glm53-base/politics145/grades.jsonl")
            q = {r["item_id"].rsplit("-", 1)[0] for r in rescore if r.get("judge") == "search"}
            cost += research_cost(q, paid)
        if name == "Stage A data":
            c, q = checks("glm53/data/sft/chosen-checks.jsonl")
            cost += c + research_cost(q, paid)
            extra = "; not logged: question-pool classifier (1,283 calls)"
        table.append((name, cost, extra))
    table.append(("First fine-tune scoring", sum(folder_cost(f) for f in scoring("sft")), ""))
    for title, folders, check_file, raw in ROUNDS:
        cost = sum(folder_cost(f) for f in folders)
        if check_file:
            c, q = checks(check_file)
            cost += c + research_cost(q, paid)
        extra = ""
        if raw:
            cost += raw_cost(raw)
            extra = "; includes GPT-6 Sol question writing"
        if "data" in title or "stopped" in title:
            extra += "; not logged: task and comply writers, Opus refusal writer"
        table.append((title, cost, extra))
    print("| Stage | Judge spend (logged) | Notes |")
    print("| --- | --- | --- |")
    for name, cost, extra in table:
        print(f"| {name} | ${cost:,.2f} | logged calls{extra} |")
    print(f"| Total | ${sum(c for _, c, _ in table):,.2f} | logged calls |")


if __name__ == "__main__":
    main()
