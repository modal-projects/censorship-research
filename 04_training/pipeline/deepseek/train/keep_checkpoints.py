"""Remove the expiry of existing checkpoints (RestClient.set_checkpoint_ttl_from_tinker_path with
ttl_seconds=None) and print each checkpoint's listed record before and after. The paths do not
change. Writes a JSON record.

    python train/with_proxy_auth.py train/keep_checkpoints.py <out json> <tinker path> [...]
"""

import json
import os
import sys
import traceback

import tinker


def record(rest, path: str) -> dict | None:
    run = path.removeprefix("tinker://").split("/")[0]
    try:
        listing = rest.list_checkpoints(run).result()
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    for c in getattr(listing, "checkpoints", []):
        d = c.model_dump() if hasattr(c, "model_dump") else dict(c)
        if str(d.get("tinker_path", "")) == path or path.endswith(str(d.get("checkpoint_id", "#"))):
            return {k: str(v) for k, v in d.items()}
    return {"listed": [str(getattr(c, "tinker_path", c))[:120] for c in getattr(listing, "checkpoints", [])][:10]}


def main() -> None:
    out, paths = sys.argv[1], sys.argv[2:]
    rest = tinker.ServiceClient().create_rest_client()
    result = {}
    for path in paths:
        entry = {"before": record(rest, path)}
        try:
            rest.set_checkpoint_ttl_from_tinker_path(path, None).result()
            entry["set_ttl_none"] = "ok"
        except Exception as e:  # noqa: BLE001
            entry["set_ttl_none"] = f"{type(e).__name__}: {str(e)[:300]}"
            entry["traceback"] = traceback.format_exc()[-600:]
        entry["after"] = record(rest, path)
        result[path] = entry
        print("KEEP", path, json.dumps({k: entry[k] for k in ("set_ttl_none", "after")})[:600])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
