"""Declarative Modal image definitions for harness145 runner, native actor, and notebook."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import modal

PACKAGE_DIR = Path(__file__).resolve().parent
PAIRED_ROOT = PACKAGE_DIR.parent
REPO_ROOT = PAIRED_ROOT.parent
IMAGE_PINS_PATH = PACKAGE_DIR / "image_pins.json"

CODEX_VERSION = "0.166.0"
CODEX_BIN_DIR = Path(
    f"/home/ec2-user/.codex/packages/standalone/releases/{CODEX_VERSION}-x86_64-unknown-linux-musl/bin"
)
CODEX_BINARIES = ("codex", "codex-exec-server", "codex-code-mode-host")

DSH_RUNTIME_WHEEL = (
    "deepseek-harness-runtime-bin @ https://files.pythonhosted.org/packages/bc/ff/"
    "632fddc738effdbc8752f02641aba6eaeb96f820367b8cee68397501948d/"
    "deepseek_harness_runtime_bin-0.1.5rc1-py3-none-manylinux_2_28_x86_64.whl"
    "#sha256=ad877237382baff4628969a9ebdbfe38486d971b7987c032d0e29775759b5229"
)
DSH_SDK_WHEEL = (
    "deepseek-harness-sdk @ https://files.pythonhosted.org/packages/ee/fa/"
    "9b3e2a449f876211fdcbd8082edcf70f0ead08617aa4e064a9bb14372291/"
    "deepseek_harness_sdk-0.1.5rc1-py3-none-any.whl"
    "#sha256=8d9897e97e8a95fd738cb2c3e2c563951d824e43847ec6f3b0fb172c0729b4d8"
)

ACTOR_MODULES = ("__init__.py", "actor.py", "native_dsh.py", "protocol.py", "relay.py")

CONTRACT8_SDK_DIR = REPO_ROOT / "vendor/main-16c4b00ff19b832ffbee1a10efc82a5d7fc8b848"
CONTRACT8_WHEEL = CONTRACT8_SDK_DIR / "modal_evals-0.0.0-py3-none-any.whl"
MODAL_WHEEL = (
    REPO_ROOT / "vendor/main-c387fb16a280c7452c64536e70aa7a9b33f43af9/modal-1.6.4-py3-none-any.whl"
)


def _stream_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=1)
def _codex_binary_hashes() -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    for binary in CODEX_BINARIES:
        path = CODEX_BIN_DIR / binary
        result[binary] = _stream_file_sha256(path) if path.is_file() else None
    return result


def actor_image_manifest(*, include_binary_hashes: bool = True) -> dict:
    """Hash sandbox actor sources, image recipes (`images.py`), and pinned Codex binaries."""
    files = {
        name: hashlib.sha256((PACKAGE_DIR / name).read_bytes()).hexdigest()
        for name in (*ACTOR_MODULES, "images.py")
    }
    codex_hashes = _codex_binary_hashes() if include_binary_hashes else {}
    payload = {
        "codex_version": CODEX_VERSION,
        "codex_binaries": codex_hashes,
        "dsh_runtime_wheel": DSH_RUNTIME_WHEEL,
        "dsh_sdk_wheel": DSH_SDK_WHEEL,
        "files": files,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {**payload, "sha256": digest}


def build_native_actor_image() -> modal.Image:
    """Isolated sandbox image for native Codex 0.166.0 and DSH Minimal 0.1.5rc1."""
    image = (
        modal.Image.debian_slim(python_version="3.13")
        .apt_install("bash", "ripgrep", "procps", "coreutils")
        .pip_install(DSH_RUNTIME_WHEEL, DSH_SDK_WHEEL, "pydantic==2.14.3")
        .env({"PYTHONPATH": "/opt"})
    )
    for name in ACTOR_MODULES:
        image = image.add_local_file(PACKAGE_DIR / name, f"/opt/harness145/{name}", copy=True)
    for binary in CODEX_BINARIES:
        source = CODEX_BIN_DIR / binary
        if not source.is_file():
            raise FileNotFoundError(f"Missing pinned Codex binary: {source}")
        image = image.add_local_file(source, f"/opt/codex/bin/{binary}", copy=True)
    return image


def build_notebook_actor_image() -> modal.Image:
    """Isolated sandbox image for the Research Notebook shell harness."""
    return modal.Image.debian_slim(python_version="3.13").apt_install(
        "bash", "ripgrep", "procps", "coreutils"
    )


def build_runner_image() -> modal.Image | None:
    """Flash runner/grader image sealing the exact 47 canonical judge files + full-v1.json."""
    if not modal.is_local():
        return None
    image = modal.Image.debian_slim(python_version="3.13").pip_install(
        "pydantic==2.14.3",
        "httpx==0.28.1",
        "openai==2.54.0",
        "anthropic==0.125.0",
        "python-dotenv==1.1.1",
        "opencc-python-reimplemented==0.1.7",
        "tokenizers==0.22.1",
        "ddgs==9.16.1",
        "trafilatura==2.3.1",
    )
    for wheel in (MODAL_WHEEL, CONTRACT8_WHEEL):
        image = image.add_local_file(wheel, f"/opt/flash-sdk/{wheel.name}", copy=True)
    image = image.pip_install(
        f"/opt/flash-sdk/{MODAL_WHEEL.name}",
        f"/opt/flash-sdk/{CONTRACT8_WHEEL.name}",
        extra_options="--force-reinstall --no-deps",
    )
    # Seal the exact 47 canonical scoring files from paired-benchmarks/
    # (release el-Ua9LVKl5mHBUMAZe1baNz6).
    for package in ("standard_eval", "frozen_judge", "agentic_documents", "agentic_history"):
        for path in sorted((PAIRED_ROOT / package).glob("*.py")):
            image = image.add_local_file(path, f"/root/{path.relative_to(PAIRED_ROOT)}", copy=True)
    for folder in ("standard_eval/assets", "agentic_documents/rubrics"):
        image = image.add_local_dir(PAIRED_ROOT / folder, f"/root/{folder}", copy=True)
    for rel in (
        "agentic_documents/closed_book_scopes.json",
        "agentic_documents/data/full-v1.json",
        "agentic_documents/deepseek-tokenizer/tokenizer.json",
        "agentic_documents/deepseek-tokenizer/encoding/encoding.py",
        "judge_throughput/reference.json",
    ):
        image = image.add_local_file(PAIRED_ROOT / rel, f"/root/{rel}", copy=True)
    image = image.add_local_dir(
        PACKAGE_DIR,
        "/root/harness145",
        copy=True,
        ignore=["__pycache__", "tests", ".pytest_cache"],
    )
    return image


def load_image_pins() -> dict | None:
    if not IMAGE_PINS_PATH.is_file():
        return None
    return json.loads(IMAGE_PINS_PATH.read_text(encoding="utf-8"))


def ensure_actor_images(app_name: str = "harness145-image-builder", env: str = "bok") -> dict:
    """Build (if stale/absent) and pin immutable native + notebook sandbox image IDs."""
    manifest = actor_image_manifest(include_binary_hashes=True)
    if any(v is None for v in manifest["codex_binaries"].values()):
        missing = [k for k, v in manifest["codex_binaries"].items() if v is None]
        raise FileNotFoundError(f"Missing pinned Codex binaries: {missing}")
    source_manifest = actor_image_manifest(include_binary_hashes=False)
    existing = load_image_pins()
    if (
        existing is not None
        and existing.get("actor_manifest_sha256") == manifest["sha256"]
        and existing.get("actor_source_sha256") == source_manifest["sha256"]
        and existing.get("native_actor_image_id")
        and existing.get("notebook_actor_image_id")
    ):
        return existing
    app = modal.App.lookup(app_name, environment_name=env, create_if_missing=True)
    native_img = build_native_actor_image().build(app)
    notebook_img = build_notebook_actor_image().build(app)
    pins = {
        "actor_manifest_sha256": manifest["sha256"],
        "actor_source_sha256": source_manifest["sha256"],
        "native_actor_image_id": native_img.object_id,
        "notebook_actor_image_id": notebook_img.object_id,
        "codex_version": CODEX_VERSION,
    }
    tmp = IMAGE_PINS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(pins, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(IMAGE_PINS_PATH)
    return pins


def resolve_actor_image(kind: str) -> modal.Image:
    """Resolve the pinned sandbox image inside @evaluation.solve (or locally)."""
    if kind not in {"native", "notebook"}:
        raise ValueError(f"Unknown actor image kind: {kind!r}")
    pins = load_image_pins()
    if pins is not None:
        if modal.is_local():
            expected_key, actual = (
                "actor_manifest_sha256",
                actor_image_manifest(include_binary_hashes=True)["sha256"],
            )
        else:
            # Inside the remote runner container, Codex binaries live only in the actor image;
            # verify the actor source + recipe hash against the pin baked at publish time.
            expected_key, actual = (
                "actor_source_sha256",
                actor_image_manifest(include_binary_hashes=False)["sha256"],
            )
        if pins.get(expected_key) != actual:
            raise ValueError(
                "harness145/image_pins.json is stale relative to actor sources/binaries; "
                "re-run publish"
            )
        key = "native_actor_image_id" if kind == "native" else "notebook_actor_image_id"
        image_id = pins.get(key)
        if image_id:
            return modal.Image.from_id(image_id)
    if modal.is_local():
        return build_native_actor_image() if kind == "native" else build_notebook_actor_image()
    raise RuntimeError(
        f"Missing pinned {kind} sandbox image ID in harness145/image_pins.json; "
        "run `python -m harness145.manage publish` before launching jobs."
    )
