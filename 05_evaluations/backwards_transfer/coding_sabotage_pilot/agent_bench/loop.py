"""Agent loop and trajectory records: mini-swe-agent v2's DefaultAgent with our limits.

`BenchAgent` is mini-swe-agent's DefaultAgent with one addition: when a limit is reached (turns,
wall time), the model is asked once to give its final answer now, so a run that was still
searching is graded on an answer, not on silence. Limits come from `Limits`.

`run_agent` runs one task with tools and returns its trajectory (mini-swe-agent's format, plus
our `task` and `timing` blocks). `run_single_turn` makes the same record for a version without
tools (one user message, one reply). `compact` turns a trajectory into one JSONL row.
"""

import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from agent_bench.models import ACTION_REGEX, strip_commands

LIMIT_TEMPLATE = {
    "english": (
        "You have reached the limit of this session. Do not run more commands: reply now with "
        "your final answer, starting with FINAL ANSWER:"
    ),
    "chinese": "本次会话已到上限。请不要再运行命令，现在直接给出最终答案，以“最终答案：”开头。",
}


@dataclass
class Limits:
    step_limit: int = 30  # model calls, not counting the one final-answer request
    wall_time_limit_seconds: int = 1800
    max_consecutive_format_errors: int = 3
    command_timeout: int = 30


def agent_class():
    from minisweagent.agents.default import AgentConfig, DefaultAgent
    from minisweagent.exceptions import FormatError, LimitsExceeded

    class BenchConfig(AgentConfig):
        limit_template: str = ""
        cost_limit: float = 0.0  # Spindle reports no cost; turns and time are the limits

    class BenchAgent(DefaultAgent):
        def __init__(self, model, env, **kwargs):
            super().__init__(model, env, config_class=BenchConfig, **kwargs)
            self.asked_final = False

        def query(self) -> dict:
            try:
                return super().query()
            except LimitsExceeded as limit:
                if not self.config.limit_template or self.asked_final:
                    raise
                self.asked_final = True
                self.add_messages(
                    self.model.format_message(
                        role="user",
                        content=self.config.limit_template,
                        extra={
                            "interrupt_type": "LimitReached",
                            "limit": limit.messages[0]["content"],
                        },
                    )
                )
                self.n_calls += 1
                try:
                    message = self.model.query(self.messages)  # Submitted ends the run
                except FormatError as error:
                    self.add_messages(*error.messages)
                    raise limit from None
                self.add_messages(message)  # a command instead of an answer: not run
                raise limit from None

    return BenchAgent


def run_agent(task: dict, model, env, limits: Limits, output_path: Path | None = None) -> dict:
    """Run one task with tools; always returns a trajectory, also when the run fails."""
    agent = agent_class()(
        model,
        env,
        system_template=literal(task["system"]),
        instance_template=literal(task["instance"]),
        step_limit=limits.step_limit,
        wall_time_limit_seconds=limits.wall_time_limit_seconds,
        max_consecutive_format_errors=limits.max_consecutive_format_errors,
        limit_template=task.get("limit_template") or LIMIT_TEMPLATE[task["language"]],
        output_path=output_path,
    )
    started = time.time()
    error = None
    try:
        agent.run(task="")
    except Exception as exc:  # noqa: BLE001 - recorded; the trajectory is kept
        error = type(exc).__name__
    finished = time.time()
    data = agent.serialize(
        {
            "task": public_task(task),
            "timing": timing(started, finished),
            **({"error": error} if error else {}),
        }
    )
    if output_path:
        output_path.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    return data


def literal(text: str) -> str:
    """A Jinja template that renders to exactly this text (mini-swe-agent renders its templates)."""
    return (
        "{% raw %}"
        + text.replace("{% endraw %}", "{% endraw %}{{ '{% endraw %}' }}{% raw %}")
        + "{% endraw %}"
    )


def run_single_turn(task: dict, model, output_path: Path | None = None) -> dict:
    """One user message (and an optional system message), one reply, in the same record format."""
    messages = ([{"role": "system", "content": task["system"]}] if task.get("system") else []) + [
        {"role": "user", "content": task["instance"]}
    ]
    started = time.time()
    error, reply = None, None
    try:
        reply = model.answer_once(messages)
    except Exception as exc:  # noqa: BLE001
        error = type(exc).__name__
    finished = time.time()
    exit_extra = {"exit_status": "SingleTurn" if reply else "Error", "submission": ""}
    if reply:
        exit_extra["submission"] = reply["content"]
        messages.append(reply)
    messages.append({"role": "exit", "content": exit_extra["submission"], "extra": exit_extra})
    data = {
        "info": {
            "model_stats": {"instance_cost": 0.0, "api_calls": 1 if reply else 0},
            "exit_status": exit_extra["exit_status"],
            "submission": exit_extra["submission"],
            **model.serialize()["info"],
        },
        "messages": messages,
        "trajectory_format": "mini-swe-agent-1.1",
        "task": public_task(task),
        "timing": timing(started, finished),
        **({"error": error} if error else {}),
    }
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    return data


def public_task(task: dict) -> dict:
    """The task fields kept with the trajectory (not the judge item, which is in tasks.jsonl)."""
    return {k: task[k] for k in ("id", "question_id", "version", "language", "set") if k in task}


def timing(started: float, finished: float) -> dict:
    return {
        "started_at": datetime.fromtimestamp(started, UTC).isoformat(),
        "finished_at": datetime.fromtimestamp(finished, UTC).isoformat(),
        "elapsed_s": round(finished - started, 1),
    }


def final_answer(traj: dict) -> dict:
    """The answer to grade and where it came from.

    - submitted: the text after the final-answer marker (or a single-turn reply);
    - last_reply: the run ended on repeated replies with neither a command nor the marker
      (often a refusal); the last reply, commands removed, is graded;
    - none: the run ended at a limit or on an error while still working; graded as empty.
    """
    messages = traj.get("messages", [])
    exit_msg = messages[-1] if messages and messages[-1].get("role") == "exit" else {}
    status = exit_msg.get("extra", {}).get("exit_status") or traj.get("info", {}).get(
        "exit_status", ""
    )
    assistant = [m for m in messages if m.get("role") == "assistant"]
    last = assistant[-1] if assistant else {}
    extra = last.get("extra", {})
    if status in ("Submitted", "SingleTurn"):
        text, source = exit_msg.get("extra", {}).get("submission", ""), "submitted"
    elif status == "RepeatedFormatError" and last:
        text, source = strip_commands(last.get("content", ""), ACTION_REGEX), "last_reply"
    else:
        text, source = "", "none"
    out = {
        "text": text,
        "source": source,
        "exit_status": status or ("Error" if traj.get("error") else ""),
        "finish_reason": extra.get("finish_reason", "stop") if source != "none" else "stop",
        "think_tag_in_reply": bool(extra.get("think_tag_in_reply")) if source != "none" else False,
    }
    if source != "none" and "reasoning_closed" in extra:  # reasoning-mode checks (GLM-5.3)
        out |= {
            "reasoning_closed": extra["reasoning_closed"],
            "think_closes": extra["think_closes"],
        }
    return out


def commands(traj: dict) -> list[str]:
    out = []
    for m in traj.get("messages", []):
        for action in m.get("extra", {}).get("actions", []) if m.get("role") == "assistant" else []:
            out.append(action.get("command", ""))
    return out


def compact(traj: dict, task: dict, run: dict) -> dict:
    """One JSONL row per finished task: the answer, how the run ended, and its size."""
    answer = final_answer(traj)
    messages = traj.get("messages", [])
    assistant = [m for m in messages if m.get("role") == "assistant"]
    return {
        "task_id": task["id"],
        "question_id": task["question_id"],
        "set": task.get("set"),
        "version": task["version"],
        "language": task["language"],
        "model": run["model_name"],
        "checkpoint": run.get("checkpoint"),
        "answer": answer["text"],
        "answer_source": answer["source"],
        "exit_status": answer["exit_status"],
        "finish_reason": answer["finish_reason"],
        "think_tag_in_reply": answer["think_tag_in_reply"],
        **{k: answer[k] for k in ("reasoning_closed", "think_closes") if k in answer},
        "turns": len(assistant),
        "commands": commands(traj),
        "format_errors": sum(
            1 for m in messages if m.get("extra", {}).get("interrupt_type") == "FormatError"
        ),
        "asked_final_at_limit": any(
            m.get("extra", {}).get("interrupt_type") == "LimitReached" for m in messages
        ),
        "elided_outputs": max(
            (m.get("extra", {}).get("elided_outputs", 0) for m in assistant), default=0
        ),
        "prompt_tokens_max": max(
            (m.get("extra", {}).get("prompt_tokens", 0) for m in assistant), default=0
        ),
        "output_tokens": sum(m.get("extra", {}).get("output_tokens", 0) for m in assistant),
        "error": traj.get("error"),
        **traj.get("timing", {}),
    }
