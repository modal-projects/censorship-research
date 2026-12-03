"""Writes to the shared `based-answers` volume from a local client, one commit per file.

`based-answers` is a v1 Modal Volume: every commit adds a layer, and while more than about 20
are not merged yet it refuses writes ("too many layers in volume. Please wait and retry"). So
each upload here retries after a wait instead of failing, and reads the file back to compare its
SHA-256 (a Modal incident in November 2026 lost data on these write paths). High-frequency
intermediate files (caches, logs written every step) belong on the v2 volume SCRATCH instead.
"""

import hashlib
import tempfile
import time
from pathlib import Path

import modal
from modal.exception import ResourceExhaustedError

SHARED = modal.Volume.from_name("based-answers", environment_name="bok")
SCRATCH = modal.Volume.from_name("based-scratch-dsv2", environment_name="bok")


def put_file(
    local: Path | str, remote: str, volume=SHARED, tries: int = 20, wait: int = 90
) -> None:
    """Upload one file, retry refused writes, then check the stored copy's SHA-256."""
    data = Path(local).read_bytes()
    remote = remote.lstrip("/")
    for attempt in range(tries):
        try:
            with volume.batch_upload(force=True) as batch:
                batch.put_file(str(local), remote)
            break
        except ResourceExhaustedError as error:
            if attempt == tries - 1:
                raise
            print(f"upload of {remote} refused ({error}); retrying in {wait} s")
            time.sleep(wait)
    stored = b"".join(volume.read_file(remote))
    if hashlib.sha256(stored).digest() != hashlib.sha256(data).digest():
        raise RuntimeError(f"{remote}: the stored copy differs from the upload")
    if remote.endswith(".jsonl"):
        rows = data.count(b"\n")
        print(f"saved {remote}: {rows} rows, checksum matches")


def put_text(text: str, remote: str, volume=SHARED) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / Path(remote).name
        local.write_text(text)
        put_file(local, remote, volume)
