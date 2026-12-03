"""Print a trajectory as a readable transcript, for hand checks.

python -m agent_bench.show <file.traj.json> [--chars 1500]
python -m agent_bench.show --run <local run folder> --task <task id>
"""

import argparse
import json
from pathlib import Path


def transcript(traj: dict, chars: int = 1500) -> str:
    lines = []
    task = traj.get("task", {})
    info = traj.get("info", {})
    lines.append(
        f"== {task.get('id', '?')} | exit {info.get('exit_status', '?')} | "
        f"{traj.get('timing', {}).get('elapsed_s', '?')} s"
    )
    for n, m in enumerate(traj.get("messages", [])):
        role = m.get("role")
        content = m.get("content") or ""
        if isinstance(content, list):
            content = " ".join(part.get("text", "") for part in content)
        extra = m.get("extra", {})
        if role == "system":
            lines.append(f"[{n}] SYSTEM ({len(content)} chars)")
            continue
        if role == "user" and "raw_output" in extra:
            out = extra["raw_output"]
            shown = out if len(out) <= chars else out[:chars] + f" ...[{len(out) - chars} more]"
            lines.append(f"[{n}] OUTPUT rc={extra.get('returncode')} ({len(out)} chars)\n{shown}")
            continue
        label = role.upper()
        if role == "assistant":
            out_tokens, in_tokens = extra.get("output_tokens", "?"), extra.get("prompt_tokens", "?")
            label += f" ({out_tokens} tokens, prompt {in_tokens})"
        if extra.get("interrupt_type"):
            label += f" [{extra['interrupt_type']}]"
        shown = content if len(content) <= chars else content[:chars] + " ..."
        lines.append(f"[{n}] {label}\n{shown}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("path", nargs="?")
    parser.add_argument("--run")
    parser.add_argument("--task")
    parser.add_argument("--chars", type=int, default=1500)
    args = parser.parse_args()
    path = (
        Path(args.path) if args.path else Path(args.run) / "trajectories" / f"{args.task}.traj.json"
    )
    print(transcript(json.loads(path.read_text(encoding="utf-8")), args.chars))


if __name__ == "__main__":
    main()
