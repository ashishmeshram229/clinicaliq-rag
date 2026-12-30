from __future__ import annotations
from ..types import ScoredChunk


def reciprocal_rank_fusion(
    lists: list[list[ScoredChunk]],
    top_k: int,
    k: int = 60,
) -> list[ScoredChunk]:
    scores: dict[str, float] = {}
    best: dict[str, ScoredChunk] = {}

    for ranked in lists:
        for rank, chunk in enumerate(ranked):
            contribution = 1.0 / (k + rank + 1)
            scores[chunk.id] = scores.get(chunk.id, 0.0) + contribution
            if chunk.id not in best or chunk.score > best[chunk.id].score:
                best[chunk.id] = chunk

    fused = []
    for chunk_id, fused_score in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]:
        c = best[chunk_id]
        fused.append(
            ScoredChunk(
                id=c.id,
                doc_id=c.doc_id,
                doc_title=c.doc_title,
                chunk_index=c.chunk_index,
                text=c.text,
                start_offset=c.start_offset,
                end_offset=c.end_offset,
                page=c.page,
                metadata=c.metadata,
                score=fused_score,
                scores={**c.scores, "fused": fused_score},
            )
        )
    return fused
