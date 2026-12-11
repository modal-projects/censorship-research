"""Build the full Arete SFT set (all 29,236 sft_accepted rows) in the dataset/v0/sft.jsonl format.

This is the data Nous trained Arete-27B on, unlike the strict cut (`answers/arete_strict.py`,
7,835 rows with accuracy >= 3 and no `factual_error` tag). Same row format and the same dropped
system message ("You are a helpful assistant."), so the two sets differ only in which rows they
keep. The dataset card names no licence; we used the data for experiments and did not share a
model trained on it.

Run from the repository root, then share the files:
    export MODAL_PROFILE=MODAL_WORKSPACE_NAME
    python3 -I nous/arete_full.py
    modal volume put -e MODAL_ENV_NAME --force OPEN_LINE_VOLUME_NAME downloads/dataset/arete-full /dataset/arete-full
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from answers.arete_strict import DOWNLOADS, SYSTEM, VERSION, ensure_source, verified_files  # noqa: E402

OUT = DOWNLOADS / "dataset" / "arete-full"

README = """# Arete full set (English SFT rows)

**Licence: the dataset card names none.** We used the rows for experiments and did not share a
model trained on them.

- Source: NousResearch/arete-data-pairs v1.0.0, config `sft_accepted` (copy on this volume:
  `/external/nous/arete-data-pairs/`), files checked against Nous's release manifest.
- All {rows:,} rows, the data Nous trained Arete-27B on. The strict cut
  (`/dataset/arete-strict/`, accuracy >= 3 and no `factual_error` tag) is a subset of it.
- Rows with a `factual_error` tag: {factual:,}. Review accuracy counts: {accuracy}.
- Format as in `/dataset/arete-strict/`: `{{"id", "messages": [user, assistant], "metadata"}}`;
  the system message "{system}" on every source row is dropped.
- Topics: {topics}.

Built by `nous/arete_full.py`.
"""


def main() -> None:
    ensure_source()
    kept = []
    for path in verified_files():
        for row in map(json.loads, path.open()):
            meta = row["metadata"]
            roles = [m["role"] for m in row["messages"]]
            if roles != ["system", "user", "assistant"] or row["messages"][0]["content"] != SYSTEM:
                raise ValueError(f"{meta['id']}: unexpected messages {roles}")
            kept.append(
                {
                    "id": meta["id"],
                    "messages": row["messages"][1:],
                    "metadata": {**meta, "source": VERSION, "license": "unconfirmed"},
                }
            )
    kept.sort(key=lambda r: r["id"])
    assert len({r["id"] for r in kept}) == len(kept), "duplicate ids"
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "sft.jsonl").open("w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
    (OUT / "README.md").write_text(
        README.format(
            rows=len(kept),
            factual=sum("factual_error" in r["metadata"]["review_issue_tags"] for r in kept),
            accuracy=", ".join(
                f"{k}: {v:,}"
                for k, v in sorted(
                    Counter(r["metadata"]["review_scores"]["accuracy"] for r in kept).items()
                )
            ),
            system=SYSTEM,
            topics=", ".join(
                f"{k} {v:,}" for k, v in Counter(r["metadata"]["topic"] for r in kept).most_common()
            ),
        )
    )
    print(f"arete-full: {len(kept)} rows -> {OUT}")


if __name__ == "__main__":
    main()
