from __future__ import annotations
import re
from ..types import ScoredChunk, Citation

SNIPPET_MAX = 320
GROUNDING_THRESHOLD = 0.2


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1}


def _is_grounded(query: str, chunk_text: str) -> bool:
    q_tokens = _tokens(query)
    if not q_tokens:
        return False
    c_tokens = _tokens(chunk_text)
    overlap = len(q_tokens & c_tokens) / len(q_tokens)
    if overlap >= GROUNDING_THRESHOLD:
        return True
    return query.lower() in chunk_text.lower()


def build_citations(query: str, chunks: list[ScoredChunk]) -> list[Citation]:
    citations = []
    for chunk in chunks:
        snippet = chunk.text[:SNIPPET_MAX].rstrip()
        if len(chunk.text) > SNIPPET_MAX:
            snippet += "…"
        citations.append(
            Citation(
                chunk_id=chunk.id,
                doc_id=chunk.doc_id,
                doc_title=chunk.doc_title,
                snippet=snippet,
                score=chunk.score,
                grounded=_is_grounded(query, chunk.text),
                page=chunk.page,
                metadata=chunk.metadata,
            )
        )
    return citations


def synthesize_answer(query: str, citations: list[Citation]) -> str:
    if not citations:
        return f'No indexed documents matched "{query}".'
    lines = [f'Based on the indexed documents, here is what was found for "{query}":\n']
    for i, c in enumerate(citations, 1):
        lines.append(f"[{i}] {c.snippet} (source: {c.doc_title})\n")
    return "\n".join(lines)
