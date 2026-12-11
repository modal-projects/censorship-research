"""Print the tinker client methods about checkpoints, archives and downloads (no server calls)."""
import inspect

import tinker

for cls in (tinker.ServiceClient, getattr(tinker, "RestClient", None)):
    if cls is None:
        continue
    for name in dir(cls):
        if any(k in name.lower() for k in ("archive", "download", "checkpoint", "export", "publish", "ttl", "rest")):
            try:
                sig = str(inspect.signature(getattr(cls, name)))
            except (TypeError, ValueError):
                sig = ""
            print(f"{cls.__name__}.{name}{sig}")
