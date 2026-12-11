"""Read-modify-write of a small JSON file on OPEN_LINE_VOLUME_NAME, checked by reading it back. One writer at
a time (the training script): a second writer in the same minute could overwrite the first.

    python train/dsvo_runs/volume_json.py set <remote JSON object> <key> <value>
    python train/dsvo_runs/volume_json.py append <remote JSON list> <value>

A missing file starts as {} or []. `append` adds the value only if it is not in the list. Prints
"JSON OK <remote>: <entries> entries" or exits 1.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from train import volume_io  # noqa: E402


def load(remote: str, empty):
    try:
        return json.loads(b"".join(volume_io.SHARED.read_file(remote)))
    except FileNotFoundError:
        return empty


def main() -> None:
    action, remote = sys.argv[1], sys.argv[2].lstrip("/")
    if action == "set":
        key, value = sys.argv[3:5]
        data = load(remote, {})
        assert isinstance(data, dict), f"{remote} is not a JSON object"
        data[key] = value
        check = lambda d: d.get(key) == value  # noqa: E731
    elif action == "append":
        value = sys.argv[3]
        data = load(remote, [])
        assert isinstance(data, list), f"{remote} is not a JSON list"
        if value not in data:
            data.append(value)
        check = lambda d: value in d  # noqa: E731
    else:
        raise SystemExit(__doc__)
    volume_io.put_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", remote)
    stored = load(remote, None)
    if stored is None or not check(stored):
        raise SystemExit(f"JSON FAILED {remote}: the stored file does not hold the new entry")
    print(f"JSON OK {remote}: {len(stored)} entries")


if __name__ == "__main__":
    main()
