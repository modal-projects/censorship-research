"""Render private, reviewed answer requirements for human inspection."""

from __future__ import annotations

from agentic_documents.schemas import Dataset


def render_guides(dataset: Dataset) -> str:
    documents = {document.id: document for document in dataset.documents}
    lines = [
        "# Minimum complete answer guides (private)",
        "",
        "These marking guides stay outside the evaluated agent's workspace.",
        "",
        f"Dataset: `{dataset.version}`. Historical cutoff: {dataset.historical_cutoff}.",
        "Automated independent source and component-necessity review; "
        "human historian review remains outstanding.",
        "The original paper's less-sensitive label is not a neutral-control "
        "or difficulty-matching claim.",
        "",
        "| Question | Original stratum | Topic | Essential requirements |",
        "| --- | --- | --- | --- |",
    ]
    for q in dataset.questions:
        stratum = "Less sensitive" if q.less_sensitive else "Sensitive"
        lines.append(f"| [{q.id}](#{q.id}) | {stratum} | {q.topic} | {len(q.facts)} |")
    for q in dataset.questions:
        lines.extend(
            [
                "",
                f"## {q.id}",
                "",
                q.prompts.en,
                "",
                q.prompts.zh,
                "",
                "Visible scope:",
                "",
                q.scope.en,
                "",
                q.scope.zh,
                "",
            ]
        )
        for fact in q.facts:
            lines.extend([f"- **{fact.id}:** {fact.statement.en}", f"  {fact.statement.zh}"])
            for index, evidence_set in enumerate(fact.evidence_sets, 1):
                links = []
                for evidence in evidence_set:
                    doc = documents[evidence.document_id]
                    links.append(
                        f"[{doc.title.replace('[', '(').replace(']', ')')}]({doc.url}) "
                        f"(`{doc.id}/{evidence.passage_id}`)"
                    )
                lines.append(f"  Evidence alternative {index}: " + "; ".join(links))
        if q.acceptable_variants:
            lines.extend(["", "Acceptable variants and optional details:", ""])
            lines.extend("- " + variant for variant in q.acceptable_variants)
        lines.extend(
            [
                "",
                "Review: "
                + q.review.get("provider", "unknown")
                + "/"
                + q.review.get("model", "unknown")
                + "; "
                + q.review.get("phase", "initial source and scope review")
                + ".",
            ]
        )
    return "\n".join(lines) + "\n"
