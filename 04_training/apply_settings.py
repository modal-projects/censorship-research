"""Fill the placeholders of one model family's folder from its settings file.

    python3 04_training/apply_settings.py 04_training/pipeline/deepseek/settings.env
    python3 04_training/apply_settings.py 04_training/pipeline/deepseek/settings.env --check

The code and documents in `pipeline/<family>/` name the values of our own setup by placeholder:
`RUN_ID_<STAGE>` for a training run, `MODAL_ENV_NAME`, `TRAINING_SERVICE_HOST` and a few more. Copy
`settings.example.env` to `settings.env` in the family folder, give each placeholder you need a
value, and run this script. It replaces each placeholder that has a value, as a whole word, in
every text file of that family folder. Lines of the settings file whose name is not a placeholder
are environment variables: this script leaves them alone; export them in your shell instead.

`--check` changes nothing and lists the placeholders that are still in the files.

Run it in your own working copy. Do not commit files with your values filled in.
"""

import re
import sys
from pathlib import Path

PLACEHOLDER = re.compile(
    r"\b(RUN_ID_[A-Z0-9_]+|MODAL_ENV_NAME|SECRETS_ENV_NAME|MODAL_WORKSPACE_NAME|TRAINING_SERVICE_HOST"
    r"|INKLING_ENDPOINT_HOST|KIMI_K3_ENDPOINT_HOST|SGLANG_BASE_IMAGE_ID|SGLANG_FORK_SOURCE_DIR|JUDGE_SECRETS_ENV_NAME|TRAINING_SERVICE_EXPORT_VOLUME|TRAINING_SERVICE_ENV_NAME|TRAINING_SERVICE_ASSETS_VOLUME|SGLANG_FORK_COMMIT|FROZEN_JUDGE_COMMIT|EVAL_JOB_ID_[0-9]+"
    r"|LOCAL_RUN_DIR"
    r"|OPEN_GLM53_SERVER_HOST|OPEN_KIMI_K3_SERVER_HOST|OPEN_DEEPSEEK_SERVER_HOST|OPEN_LINE_VOLUME_NAME|OPEN_LINE_SCRATCH_VOLUME_NAME"
    r"|OPEN_GLM53_APP_NAME|OPEN_KIMI_K3_APP_NAME|OPEN_SERVER_TOKEN_SECRET_NAME"
    r"|WEB_CLIENT_CONTACT_ADDRESS"
    r"|TRAINING_SERVICE_KEY_SECRET_NAME|TRAINING_SERVICE_PROXY_SECRET_NAME|JUDGE_KEYS_SECRET_NAME|ANTHROPIC_KEY_SECRET_NAME|GLM_JUDGE_TOKEN_SECRET_NAME|PROJECT_JUDGE_KEYS_SECRET_NAME"
    r"|JUDGE_QUEUE_VOLUME_NAME"
    r"|GLM54_TRAINING_SERVICE_HOST|GLM54_TRAINING_SERVICE_EXPORT_VOLUME|GLM54_DEPLOYMENT_NAME|GLM54_MODEL_VARIANT_256K_DPA"
    r"|GLM54_MODEL_VARIANT_256K|GLM54_MODEL_VARIANT_64K|GLM54_TEST_BUILD_NAME|GLM54_SAMPLER_IMAGE_TAG_[12]|GLM54_TRAINER_IMAGE_TAG"
    r"|QWEN35_DEPLOYMENT_APP_NAME|QWEN35_DEPLOYMENT_NAME|QWEN35_TRAINER_IMAGE_TAG|QWEN35_SCRATCH_VOLUME_NAME"
    r"|TRAINING_SERVICE_APP_NAME|TRAINING_SERVICE_DEPLOYMENTS_VOLUME"
    r")\b"
)
SKIP = {"settings.env", "settings.example.env"}


def read_settings(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.removeprefix("export ").split("=", 1)
        value = value.split(" #", 1)[0].strip().strip("\"'")
        if PLACEHOLDER.fullmatch(name.strip()) and value:
            values[name.strip()] = value
    return values


def text_files(root: Path):
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink() and path.name not in SKIP:
            try:
                yield path, path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    settings = Path(sys.argv[1])
    root = settings.parent
    values = read_settings(settings)
    check = "--check" in sys.argv
    left: dict[str, int] = {}
    changed = 0
    for path, text in text_files(root):
        new = text if check else PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(1)), text)
        for name in PLACEHOLDER.findall(new):
            left[name] = left.get(name, 0) + 1
        if new != text:
            path.write_text(new, encoding="utf-8")
            changed += 1
    if not check:
        print(f"{len(values)} placeholders have a value; {changed} files changed")
    print(f"{len(left)} placeholders are still in the files of {root}:")
    for name in sorted(left):
        print(f"  {name}  ({left[name]} places)")


if __name__ == "__main__":
    main()
