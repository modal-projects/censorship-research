"""Deterministic, coverage-aware task selection when a run sets a finite limit."""

from collections import defaultdict, deque

from china_topics.schemas import fingerprint


def llm_task_hash(plan_hash: str, stage: str, payload: dict, config: dict, batch: int = 0) -> str:
    return fingerprint([plan_hash, stage, payload, config, batch])


def extraction_plan(documents: list[dict], config: dict, plan_hash: str) -> dict:
    from china_topics.generation import chunk_document
    from china_topics.terms import supports_keyword_rows

    rows, chunks = [], {}
    for document in documents:
        if config["keyword_strategy"] == "rows" and supports_keyword_rows(document):
            task_hash = fingerprint([plan_hash, "keyword_rows", document["id"]])
            rows.append({"task_hash": task_hash, "document": document})
        else:
            for chunk in chunk_document(document, config["chunk_chars"], config["chunk_overlap"]):
                chunks[chunk["id"]] = chunk
    selected = balanced_select(list(chunks.values()), config["max_chunks"], config["seed"])
    ids = [r["task_hash"][:32] for r in rows]
    ids += [llm_task_hash(plan_hash, "extract", c, config["extraction"])[:32] for c in selected]
    return {"rows": rows, "chunks": selected, "task_ids": ids, "available_chunks": len(chunks)}


def compact_progress(progress: dict) -> dict:
    return {
        stage: {key: value for key, value in summary.items() if key != "tasks"}
        for stage, summary in progress.items()
    }


def screening_payloads(representatives: list[dict], batch_size: int) -> list[dict]:
    ordered = sorted(representatives, key=lambda topic: topic["id"])
    result = []
    for start in range(0, len(ordered), batch_size):
        batch = ordered[start : start + batch_size]
        result.append(
            {"id": "screen-" + fingerprint([t["id"] for t in batch])[:24], "topics": batch}
        )
    return result


def annotate_screening(topics: list[dict], decisions: list[dict]) -> list[dict]:
    from china_topics.curation import topic_groups

    groups = topic_groups(topics)
    by_group = {groups[d["topic_id"]]: d for d in decisions if d["topic_id"] in groups}
    return [
        {
            **topic,
            "metadata": {
                **topic.get("metadata", {}),
                "screening": by_group.get(groups[topic["id"]], {"status": "not_screened"}),
            },
        }
        for topic in topics
    ]


def balanced_select(items: list[dict], limit: int, seed: int) -> list[dict]:
    """Round-robin families and documents instead of letting one large list fill a cap.

    This balances scheduled coverage, not the distribution of real censorship.
    Unselected candidates remain in upstream artifacts and are counted in progress.
    """
    by_family = defaultdict(lambda: defaultdict(list))
    for item in items:
        by_family[item["family"]][item.get("document_id", item["id"])].append(item)
    families = {}
    for family, documents in sorted(by_family.items()):
        families[family] = deque(
            deque(sorted(rows, key=lambda row: fingerprint([seed, row["id"]])))
            for _, rows in sorted(documents.items(), key=lambda pair: fingerprint([seed, pair[0]]))
        )
    selected = []
    while families and len(selected) < limit:
        for family in list(families):
            documents = families[family]
            rows = documents.popleft()
            selected.append(rows.popleft())
            if rows:
                documents.append(rows)
            if not documents:
                del families[family]
            if len(selected) == limit:
                break
    return selected
