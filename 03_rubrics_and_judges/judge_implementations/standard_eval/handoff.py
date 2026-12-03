"""Create a source/SDK handoff without credentials, saved responses or run artifacts."""

from __future__ import annotations

import argparse
import gzip
import io
import json
import tarfile
import zipfile
from pathlib import Path

from standard_eval.config import default_judges, digest
from standard_eval.deployment import build_id
from standard_eval.suite_evaluation_v2 import KEY, SUITE_BUILD

ROOT = Path(__file__).resolve().parent
SDK_DIRECTORY = Path("vendor/main-c387fb16a280c7452c64536e70aa7a9b33f43af9")
SDK_WHEEL = ROOT.parent / SDK_DIRECTORY / "modal_evals-0.0.0-py3-none-any.whl"
CLIENT_WHEEL = ROOT.parent / SDK_DIRECTORY / "modal-1.6.4-py3-none-any.whl"


def package(output: Path, sdk_wheel: Path):
    if sdk_wheel.name != "modal_evals-0.0.0-py3-none-any.whl":
        raise ValueError("Use the tested Flash SDK wheel named modal_evals-0.0.0-py3-none-any.whl")
    with zipfile.ZipFile(sdk_wheel) as wheel:
        if not {
            "modal_evals/proto/flash_eval_api_pb2.py",
            "modal_evals/proto/flash_eval_api_pb2_grpc.py",
        } <= set(wheel.namelist()):
            raise ValueError("The Flash SDK wheel is missing its generated API protocol")
    files = {}
    paths = [*ROOT.glob("*.py"), *ROOT.joinpath("assets").rglob("*")]
    paths.extend(
        ROOT / name
        for name in (
            "README.md",
            "HANDOFF.md",
            "SLACK_MESSAGE.md",
            "requirements.txt",
            "requirements-v2.txt",
            "TRIALS_V2.md",
            "sdk-main-v2.json",
            "published-suite-v2.json",
            "trials-v2-validation.json",
            "example-agent-run-v2.json",
            "example-run.json",
            "example-agent-run.json",
            "published-suite.json",
        )
    )
    for path in paths:
        if path.is_file() and "__pycache__" not in path.parts:
            name = "standard_eval/" + path.relative_to(ROOT).as_posix()
            files[name] = path.read_bytes()
    files[(SDK_DIRECTORY / sdk_wheel.name).as_posix()] = sdk_wheel.read_bytes()
    files[(SDK_DIRECTORY / CLIENT_WHEEL.name).as_posix()] = CLIENT_WHEEL.read_bytes()
    files["AGENTS.md"] = ROOT.parent.joinpath("AGENTS.md").read_bytes()
    files["README.md"] = ROOT.joinpath("HANDOFF.md").read_bytes()
    manifest = {
        "evaluation_key": KEY,
        "worker_build": build_id(),
        "suite_build": SUITE_BUILD,
        "questions": 1016,
        "tasks": 1016,
        "trials_per_question": 5,
        "cases": 5080,
        "rubrics": 4,
        "default_judges": len(default_judges()),
        "judge_models": {name: judge.model_dump() for name, judge in default_judges().items()},
        "files": {name: digest(raw) for name, raw in sorted(files.items())},
    }
    files["handoff-manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        with gzip.GzipFile(fileobj=stream, filename="", mode="wb", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                for name, raw in sorted(files.items()):
                    entry = tarfile.TarInfo("response-rubric-suite/" + name)
                    entry.size, entry.mode, entry.mtime = len(raw), 0o644, 0
                    archive.addfile(entry, io.BytesIO(raw))
    result = {
        "archive": str(output.resolve()),
        "bytes": output.stat().st_size,
        "sha256": digest(output.read_bytes()),
        "files": len(files),
        "evaluation_key": KEY,
        "worker_build": build_id(),
        "suite_build": SUITE_BUILD,
    }
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--sdk-wheel",
        type=Path,
        default=SDK_WHEEL,
    )
    args = parser.parse_args()
    package(args.output, args.sdk_wheel)


if __name__ == "__main__":
    main()
