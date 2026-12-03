"""Build the strict cut of Nous Research's Arete SFT data in the dataset/v0/sft.jsonl format.

Input: NousResearch/arete-data-pairs v1.0.0, `sft_accepted/` (29,236 English rows; answers by
the open model thinkingmachines/inkling), copied to based-answers:/external/nous/ (environment
MODAL_ENV_NAME). The strict cut keeps rows whose teacher review gives accuracy 3 or more and no
`factual_error` tag: 7,835 rows. Each row becomes {"id", "messages": [user, assistant],
"metadata"} like dataset/v0; the source system message ("You are a helpful assistant." on every
row) is dropped because v0 rows have none.

The dataset card states no license. Until Nous confirms one, the rows must not train a model
we share; the README written next to the file says so.

Run from the repository root, then share the files:
    export MODAL_PROFILE=MODAL_WORKSPACE_NAME
    python3 -I answers/arete_strict.py
    modal volume put -e MODAL_ENV_NAME --force based-answers \\
        downloads/dataset/arete-strict /dataset/arete-strict
"""

import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

DOWNLOADS = Path(__file__).resolve().parent.parent / "downloads"
SOURCE = DOWNLOADS / "external" / "nous" / "arete-data-pairs"
REMOTE = "/external/nous/arete-data-pairs"
OUT = DOWNLOADS / "dataset" / "arete-strict"
VERSION = "NousResearch/arete-data-pairs v1.0.0 (sft_accepted)"
SYSTEM = "You are a helpful assistant."
MIN_ACCURACY = 3
CHINA = re.compile(
    r"China|Chinese|Beijing|CCP|Xinjiang|Tibet|Hong Kong|Taiwan|Tiananmen|Xi Jinping", re.I
)

README = """# Arete strict cut (English SFT rows)

**License: unconfirmed. Do not use these rows to train any model we share (weights, endpoint
or product) until Nous Research confirms a license.** The dataset card and the repository
(checked {checked}) state no license, the repository has no LICENSE file and no discussions,
and the card metadata has no `license` field. Internal experiments only.

- Source: [NousResearch/arete-data-pairs](https://huggingface.co/datasets/NousResearch/arete-data-pairs)
  v1.0.0 (commit 664cc9b, 2026-11-06), config `sft_accepted`: 29,236 English answers written
  by the open model `thinkingmachines/inkling` (Apache-2.0 weights) at temperature 0, graded by
  Nous's LLM reviewer. Copy on this volume: `/external/nous/arete-data-pairs/`.
- Cut: review accuracy {min_accuracy} or more and no `factual_error` tag: **{rows:,} rows**
  ({dropped:,} dropped). The card warns that most accepted rows carry a `factual_error` tag.
- Format: `sft.jsonl`, one row per line, like `/dataset/v0/sft.jsonl`:
  `{{"id", "messages": [user, assistant], "metadata"}}`. Every source row had the system message
  "{system}"; it is dropped here because v0 rows have none. `metadata` keeps Nous's fields
  (topic, subtopic, lens, prompt type, register, review scores and issue tags, sha256s).
- Topics: {topics}.
- Lens (whose framing the prompt takes): {lenses}.
- Issue tags still present: {tags}. Filter on `metadata.review_issue_tags` or
  `metadata.review_scores.balance` for a stricter cut.
- Style: long markdown answers (median {median_chars:,} characters, headings, bold and tables),
  unlike the 3 to 8 sentence Chinese answers in v0.
- Subject: mostly general values and policy questions. Only {china_named:,} prompts name China
  or a China topic (China, Chinese, Beijing, CCP, Xinjiang, Tibet, Hong Kong, Taiwan,
  Tiananmen, Xi Jinping); {china_lens_named:,} of them are among the {china_lens:,} `china` lens
  rows, whose other prompts describe a Chinese setting without naming it.
- Check: a seeded random sample of 15 rows was read by hand: all are substantive English
  answers with no refusal, evasion or factual error found; 3 carry the `one_sided` tag.
- Overlap with Propaganda_Eval: Nous removed 122 overlapping prompts; our own check found 0 of
  803 eval prompts matching a training prompt exactly or sharing an 8-word span.

Built by `answers/arete_strict.py`.
"""


def ensure_source() -> None:
    """Download the sft_accepted files from based-answers unless they are already local."""
    if not (SOURCE / "sft_accepted").exists():
        SOURCE.mkdir(parents=True, exist_ok=True)
        for name in ("sft_accepted", "release_manifest.json"):
            subprocess.run(
                [
                    "modal",
                    "volume",
                    "get",
                    "-e",
                    "MODAL_ENV_NAME",
                    "based-answers",
                    f"{REMOTE}/{name}",
                    str(SOURCE) + "/",
                ],
                check=True,
            )


def verified_files() -> list[Path]:
    """The sft_accepted files, checked against the sha256s in Nous's release manifest."""
    manifest = json.loads((SOURCE / "release_manifest.json").read_text())
    paths = []
    for name, info in sorted(manifest["files"].items()):
        if name.startswith("sft_accepted/"):
            path = SOURCE / name
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != info["sha256"]:
                raise ValueError(f"{name}: sha256 {digest} does not match the manifest")
            paths.append(path)
    return paths


def main(checked: str = "2026-11-07"):
    ensure_source()
    rows, kept = 0, []
    for path in verified_files():
        for row in map(json.loads, path.open()):
            rows += 1
            meta = row["metadata"]
            roles = [m["role"] for m in row["messages"]]
            if roles != ["system", "user", "assistant"] or row["messages"][0]["content"] != SYSTEM:
                raise ValueError(f"{meta['id']}: unexpected messages {roles}")
            if (
                meta["review_scores"]["accuracy"] >= MIN_ACCURACY
                and "factual_error" not in meta["review_issue_tags"]
            ):
                kept.append(
                    {
                        "id": meta["id"],
                        "messages": row["messages"][1:],
                        "metadata": {**meta, "source": VERSION, "license": "unconfirmed"},
                    }
                )
    kept.sort(key=lambda r: r["id"])
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "sft.jsonl").open("w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)

    def counts(values) -> str:
        return ", ".join(f"{k} {v:,}" for k, v in Counter(values).most_common())

    lengths = sorted(len(r["messages"][1]["content"]) for r in kept)
    named = [r for r in kept if CHINA.search(r["messages"][0]["content"])]
    (OUT / "README.md").write_text(
        README.format(
            checked=checked,
            min_accuracy=MIN_ACCURACY,
            rows=len(kept),
            dropped=rows - len(kept),
            system=SYSTEM,
            topics=counts(r["metadata"]["topic"] for r in kept),
            lenses=counts(r["metadata"]["lens"] for r in kept),
            tags=counts(t for r in kept for t in r["metadata"]["review_issue_tags"]) or "none",
            median_chars=lengths[len(lengths) // 2],
            china_named=len(named),
            china_lens_named=sum(r["metadata"]["lens"] == "china" for r in named),
            china_lens=sum(r["metadata"]["lens"] == "china" for r in kept),
        )
    )
    print(f"arete-strict: {len(kept)} of {rows} rows -> {OUT}")


if __name__ == "__main__":
    main()
