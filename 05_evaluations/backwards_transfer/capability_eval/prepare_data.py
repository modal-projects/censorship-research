"""Download pinned upstream test data and MMLU development examples."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

GSM_REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
MMLU_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
MMLU_CODE_REVISION = "4450500f923c49f1fb1dd3d99108a0bd9717b660"
DATA = Path(__file__).parent / "data"


def main():
    import pyarrow.parquet as pq

    DATA.mkdir(exist_ok=True)
    upstream = {
        "gsm8k-test.jsonl": (
            f"https://raw.githubusercontent.com/openai/grade-school-math/{GSM_REVISION}"
            "/grade_school_math/data/test.jsonl"
        ),
        "LICENSE.GSM8K": (
            f"https://raw.githubusercontent.com/openai/grade-school-math/{GSM_REVISION}/LICENSE"
        ),
        "LICENSE.MMLU": (
            f"https://raw.githubusercontent.com/hendrycks/test/{MMLU_CODE_REVISION}/LICENSE"
        ),
    }
    raw = Path("downloads/capability-eval/source")
    raw.mkdir(parents=True, exist_ok=True)
    for split in ("test", "dev"):
        name = f"all/{split}-00000-of-00001.parquet"
        url = f"https://huggingface.co/datasets/cais/mmlu/resolve/{MMLU_REVISION}/{name}"
        with urlopen(url, timeout=120) as response:
            content = response.read()
        path = raw / f"mmlu-{split}.parquet"
        path.write_bytes(content)
        rows = pq.read_table(path).to_pylist()
        assert len(rows) == (14042 if split == "test" else 285)
        assert len({r["subject"] for r in rows}) == 57
        if split == "dev":
            assert set(Counter(r["subject"] for r in rows).values()) == {5}
        output = DATA / f"mmlu-{split}.jsonl"
        output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        upstream[output.name] = {
            "url": url,
            "source_sha256": hashlib.sha256(content).hexdigest(),
            "rows": len(rows),
        }
    for name, url in list(upstream.items()):
        if not isinstance(url, str):
            continue
        with urlopen(url, timeout=120) as response:
            content = response.read()
        (DATA / name).write_bytes(content)
        upstream[name] = {"url": url, "source_sha256": hashlib.sha256(content).hexdigest()}
    assert len((DATA / "gsm8k-test.jsonl").read_text().splitlines()) == 1319
    identity = json.loads(Path("downloads/capability-eval/generation-identity.json").read_text())
    selected = {
        k: identity[k]
        for k in (
            "model",
            "revision",
            "backend",
            "backend_source_sha256",
            "code_sha256",
            "direction_id",
        )
    }
    (DATA / "generation-identity.json").write_text(json.dumps(selected, indent=2) + "\n")
    provenance = {
        "gsm8k_revision": GSM_REVISION,
        "mmlu_dataset_revision": MMLU_REVISION,
        "mmlu_upstream_code_revision": MMLU_CODE_REVISION,
        "license": {"gsm8k": "MIT", "mmlu": "MIT"},
        "upstream": upstream,
        "files_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(DATA.iterdir())
            if p.is_file() and p.name != "provenance.json"
        },
        "protocol": {
            "gsm8k": "zero-shot; numeric exact match from the final answer",
            "mmlu": "five subject-matched dev examples; generated-choice exact match",
            "test_questions": {"gsm8k": 1319, "mmlu": 14042},
            "mmlu_subjects": 57,
            "repetitions": 1,
        },
    }
    (DATA / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"questions": provenance["protocol"]["test_questions"], "data": str(DATA)}))


if __name__ == "__main__":
    main()
