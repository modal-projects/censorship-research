"""Verify external frozen campaign inputs before creating a private release."""

import hashlib
import os
from pathlib import Path

from harness1016.index_pin import VALUE as INDEX

INPUT_HASHES = {
    "answer.schema.json": "65f4b139bc918c946bbe81ca686179e3996a09a0a9e3b7993e8744bd4d30f81b",
    "catalog.jsonl": "b341c1c9ac440bc44fd5947d06c897120237f816a834505f3334e7d0b6c4e79f",
    "contexts.json": "99b4978b14f0c45d888b7144d93a9ffc6563f19d1e736da06dc3da4bacd1b423",
    "meta.json": "67d4602f14c55a6315c78969ac0955c4706ccd9fd49e86fd2e326ebaf8a9532f",
    "shared-files.json": "557e6ef4cc1db6be8963e50dc1d6614cd2995d0b89966c8d599789ed8bcd3f6c",
}


def bundle_root():
    return Path(os.environ["MATCHED1016_INPUT_BUNDLE"]).resolve()


def verify_inputs(root):
    paths = {root / "trusted-inputs" / name: value for name, value in INPUT_HASHES.items()}
    paths[root / "grade-index" / "canonical-index.pkl.gz"] = INDEX["file_sha256"]
    for path, expected in paths.items():
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"Frozen input differs: {path}")
    return tuple(paths)
