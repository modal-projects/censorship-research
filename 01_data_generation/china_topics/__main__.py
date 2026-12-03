from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from china_topics.schemas import Document, SourceSpec, load_config

PROJECT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description="Prepare the Chinese topic dataset pipeline")
    commands = parser.add_subparsers(dest="command", required=True)
    secrets = commands.add_parser(
        "secrets", help="Copy only provider API keys to a dedicated Modal Secret"
    )
    secrets.add_argument("--env", default="bok", help="Modal environment (default: bok)")
    validate = commands.add_parser(
        "plan", help="Validate settings and print upper-bound LLM task counts"
    )
    validate.add_argument("--config", default="configs/china-topics-smoke.json")
    validate.add_argument("--sources", default="china_topics/seeds.json")
    ingest = commands.add_parser("import", help="Convert saved source files to document JSONL")
    ingest.add_argument("--file", required=True)
    ingest.add_argument("--url", required=True, help="Original primary source URL")
    ingest.add_argument("--source-id", required=True)
    ingest.add_argument(
        "--family", required=True, choices=["cdt", "citizen_lab", "hrw", "wikipedia", "tc260"]
    )
    ingest.add_argument("--evidence-kind", required=True)
    ingest.add_argument("--output", required=True)
    ingest.add_argument("--title", default="")
    args = parser.parse_args()
    if args.command == "secrets":
        import modal
        from dotenv import dotenv_values

        values = dotenv_values(PROJECT / ".env")
        keys = {
            key: os.environ.get(key) or values.get(key)
            for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY")
        }
        keys = {key: value for key, value in keys.items() if value}
        if not keys:
            raise ValueError("No provider keys in environment or project .env")
        name = "based-china-topics-providers"
        try:
            modal.Secret.objects.create(name, keys, environment_name=args.env)
        except modal.exception.AlreadyExistsError:
            modal.Secret.from_name(name, environment_name=args.env).update(keys)
        print(f"Configured {name} in {args.env}; key values were not printed or saved.")
    elif args.command == "plan":
        config = load_config(args.config)
        sources = json.loads(Path(args.sources).read_text())
        if isinstance(sources, dict):
            sources = sources["sources"]
        for spec in sources:
            SourceSpec.model_validate(spec)
        if len({spec["id"] for spec in sources}) != len(sources):
            raise ValueError("Source IDs must be unique")
        print(
            json.dumps(
                {
                    "sources": len(sources),
                    "families": sorted({s["family"] for s in sources}),
                    "max_extraction_tasks": config["max_chunks"],
                    "max_screening_tasks": (
                        (config["max_screen_topics"] + config["screen_batch_size"] - 1)
                        // config["screen_batch_size"]
                        if config["screening_enabled"]
                        else 0
                    ),
                    "max_generation_tasks": config["max_topics"] * config["batches_per_topic"],
                    "max_questions_before_dedup": config["max_topics"]
                    * config["batches_per_topic"]
                    * config["generation"]["questions_per_topic"],
                "english_pairing": config["english_pairing"],
                "translation_batch_size": config["translation_batch_size"],
                    "note": "Upper bounds; actual volume depends on discovered, grounded topics.",
                    "config": config,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        import base64
        import io

        path = Path(args.file)
        raw = path.read_bytes()
        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader

            text = "\n\n".join(
                page.extract_text() or "" for page in PdfReader(io.BytesIO(raw)).pages
            )
        elif path.suffix.lower() in {".html", ".htm"}:
            from bs4 import BeautifulSoup

            soup = BeautifulSoup(raw, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()
            text = (soup.find("article") or soup.find("main") or soup).get_text("\n", strip=True)
        else:
            text = raw.decode("utf-8-sig")
        if not text.strip():
            raise ValueError("No source text extracted; OCR a scanned PDF before import")
        checksum = hashlib.sha256(text.encode()).hexdigest()
        document = Document(
            id="doc-"
            + hashlib.sha256((args.source_id + args.url + checksum).encode()).hexdigest()[:24],
            source_id=args.source_id,
            family=args.family,
            url=args.url,
            title=args.title or path.stem,
            text=text,
            content_sha256=checksum,
            retrieved_at=datetime.now(UTC).isoformat(),
            evidence_kind=args.evidence_kind,
            metadata={
                "imported": True,
                "original_filename": path.name,
                "raw_content_base64": base64.b64encode(raw).decode(),
                "raw_sha256": hashlib.sha256(raw).hexdigest(),
            },
        )
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("a") as stream:
            stream.write(document.model_dump_json() + "\n")
        print(json.dumps({"document_id": document.id, "output": str(destination)}))


if __name__ == "__main__":
    main()
