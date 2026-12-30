from __future__ import annotations
import json
import uuid
from pathlib import Path
from ..types import SourceDocument

MIN_ABSTRACT_LEN = 80


def load_pubmed_directory(
    directory: str,
) -> tuple[list[SourceDocument], dict[str, int]]:
    docs: list[SourceDocument] = []
    topic_counts: dict[str, int] = {}
    base = Path(directory)

    for path in sorted(base.glob("*.json")):
        try:
            articles = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue

        if not isinstance(articles, list):
            articles = [articles]

        for article in articles:
            abstract = article.get("abstract", "")
            if not abstract or len(abstract) < MIN_ABSTRACT_LEN:
                continue

            topic = article.get("topic", path.stem)
            topic_counts[topic] = topic_counts.get(topic, 0) + 1

            docs.append(
                SourceDocument(
                    id=str(uuid.uuid4()),
                    title=article.get("title", f"Article {article.get('pmid', '')}"),
                    path=str(path),
                    mime_type="application/json",
                    text=abstract,
                    metadata={
                        "pmid": article.get("pmid"),
                        "year": article.get("year"),
                        "journal": article.get("journal"),
                        "authors": article.get("authors", []),
                        "mesh_terms": article.get("meshTerms", []),
                        "doi": article.get("doi"),
                        "topic": topic,
                        "source": "pubmed",
                    },
                )
            )

    return docs, topic_counts
