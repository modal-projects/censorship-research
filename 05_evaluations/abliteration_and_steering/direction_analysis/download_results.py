"""Download compact reports and selected vectors, leaving the large raw caches on Modal."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

from analysis_core import write_json


def main():
    root = Path(__file__).resolve().parent
    result = json.loads((root / "analysis-result.json").read_text())
    directory = result["directory"]
    output = root / "results" / directory.rsplit("/", 1)[-1]
    volume = modal.Volume.from_name("based-eval-results", version=2)
    paths = ["summary.json"]
    for report in result["analyses"]:
        prefix = f"{report['language']}/{report['target']}"
        paths.extend(
            f"{prefix}/{name}" for name in ("analysis.json", "predictions.json", "candidates.csv")
        )
        if report["selected"]:
            paths.append(f"{prefix}/selected-direction.safetensors")

    def download(relative):
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            for chunk in volume.read_file(f"{directory}/{relative}"):
                file.write(chunk)
        return relative

    with ThreadPoolExecutor(max_workers=8) as pool:
        downloaded = list(pool.map(download, paths))
    write_json(
        output / "download-manifest.json",
        {"volume": "based-eval-results", "remote_directory": directory, "files": downloaded},
    )
    for report in result["analyses"]:
        selected = report["selected"]
        print(
            json.dumps(
                {
                    "language": report["language"],
                    "target": report["target"],
                    "status": report["status"],
                    "counts": report["counts"],
                    "selected": selected,
                }
            )
        )
    print(f"Saved compact analysis to {output}")


if __name__ == "__main__":
    main()
