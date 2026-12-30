from __future__ import annotations
import math
from .base import VectorStore
from ..types import EmbeddedChunk, ScoredChunk


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


class MemoryStore(VectorStore):
    name = "memory"

    def __init__(self) -> None:
        self._chunks: list[EmbeddedChunk] = []

    async def init(self, dimension: int) -> None:
        pass

    async def upsert(self, chunks: list[EmbeddedChunk]) -> None:
        existing_ids = {c.id for c in self._chunks}
        for chunk in chunks:
            if chunk.id in existing_ids:
                self._chunks = [c for c in self._chunks if c.id != chunk.id]
            self._chunks.append(chunk)

    async def search(self, vector: list[float], top_k: int) -> list[ScoredChunk]:
        scored = []
        for chunk in self._chunks:
            score = _cosine(vector, chunk.embedding)
            scored.append(
                ScoredChunk(
                    id=chunk.id,
                    doc_id=chunk.doc_id,
                    doc_title=chunk.doc_title,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    start_offset=chunk.start_offset,
                    end_offset=chunk.end_offset,
                    page=chunk.page,
                    metadata=chunk.metadata,
                    score=score,
                    scores={"dense": score},
                )
            )
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[:top_k]

    async def clear(self) -> None:
        self._chunks.clear()

    async def count(self) -> int:
        return len(self._chunks)
