"""Score every IFEval answer in downloads/general/generations/ with lm-eval's checker (strict, whole
prompt), writing downloads/general/ifeval-scores.jsonl for nous/general_report.py.

Two checks are random unless seeded: langdetect (language checks) and lm-eval's letter-frequency
check, which fills a missing setting with random.choice. Both seeds are fixed (Python's random
before every answer) so scores are reproducible. Runs locally:
    uv run --no-project --python 3.12 --with lm-eval==0.4.9.1 --with langdetect \\
        --with immutabledict --with nltk python -I nous/general_ifeval.py downloads/general
"""

import json
import random
import sys
from pathlib import Path

import nltk
from langdetect import DetectorFactory

DetectorFactory.seed = 0
for package in ("punkt", "punkt_tab"):
    nltk.download(package, quiet=True)

from lm_eval.tasks.ifeval.utils import process_results  # noqa: E402

root = Path(sys.argv[1])
docs = {}
for line in (root / "items.jsonl").open():
    item = json.loads(line)
    if item["bench"] == "ifeval":
        docs[item["id"]] = item["doc"]
rows = []
for path in sorted((root / "generations").glob("*.jsonl")):
    for line in path.open():
        g = json.loads(line)
        if g["id"] in docs:
            random.seed(0)
            rows.append(
                {"variant": path.stem, "id": g["id"], **process_results(docs[g["id"]], [g["text"]])}
            )
(root / "ifeval-scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
print(len(rows), "IFEval answers scored")
