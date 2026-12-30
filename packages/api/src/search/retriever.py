from __future__ import annotations
import asyncio
import time
from ..types import Chunk, ScoredChunk, MetadataFilter
from ..embeddings.base import EmbeddingProvider
from ..store.base import VectorStore
from .bm25 import BM25Index
from .fusion import reciprocal_rank_fusion


class RetrieveResult:
    def __init__(
        self,
        results: list[ScoredChunk],
        embed_ms: float,
        dense_search_ms: float,
        sparse_search_ms: float,
        fusion_ms: float,
    ) -> None:
        self.results = results
        self.embed_ms = embed_ms
        self.dense_search_ms = dense_search_ms
        self.sparse_search_ms = sparse_search_ms
        self.fusion_ms = fusion_ms


class HybridRetriever:
    def __init__(
        self,
        embedder: EmbeddingProvider,
        store: VectorStore,
        dense_top_k: int = 25,
        sparse_top_k: int = 25,
        fused_top_k: int = 20,
        rrf_k: int = 60,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._bm25 = BM25Index()
        self._dense_top_k = dense_top_k
        self._sparse_top_k = sparse_top_k
        self._fused_top_k = fused_top_k
        self._rrf_k = rrf_k

    def add_to_bm25(self, chunks: list[Chunk]) -> None:
        self._bm25.add(chunks)

    async def retrieve(
        self,
        queries: list[str],
        mode: str = "hybrid",
        top_k: int | None = None,
        filters: MetadataFilter | None = None,
    ) -> RetrieveResult:
        final_k = top_k or self._fused_top_k

        t0 = time.perf_counter()
        embeddings = await self._embedder.embed(queries)
        embed_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        dense_tasks = [
            self._store.search(emb, self._dense_top_k) for emb in embeddings
        ]
        dense_lists: list[list[ScoredChunk]] = await asyncio.gather(*dense_tasks)
        dense_search_ms = (time.perf_counter() - t1) * 1000

        if mode == "baseline":
            merged = _dedup_max(dense_lists)
            merged = _apply_filters(merged, filters)
            return RetrieveResult(
                merged[:final_k], embed_ms, dense_search_ms, 0.0, 0.0
            )

        t2 = time.perf_counter()
        sparse_lists = [self._bm25.search(q, self._sparse_top_k) for q in queries]
        sparse_search_ms = (time.perf_counter() - t2) * 1000

        t3 = time.perf_counter()
        all_lists = dense_lists + sparse_lists
        fused = reciprocal_rank_fusion(all_lists, top_k=final_k, k=self._rrf_k)
        fusion_ms = (time.perf_counter() - t3) * 1000

        fused = _apply_filters(fused, filters)
        return RetrieveResult(fused[:final_k], embed_ms, dense_search_ms, sparse_search_ms, fusion_ms)

    async def ingest(self, chunks: list) -> None:
        from ..types import EmbeddedChunk
        embedded: list[EmbeddedChunk] = []
        for chunk in chunks:
            if isinstance(chunk, EmbeddedChunk):
                embedded.append(chunk)
        await self._store.upsert(embedded)
        plain = [
            Chunk(
                id=c.id,
                doc_id=c.doc_id,
                doc_title=c.doc_title,
                chunk_index=c.chunk_index,
                text=c.text,
                start_offset=c.start_offset,
                end_offset=c.end_offset,
                page=c.page,
                metadata=c.metadata,
            )
            for c in chunks
        ]
        self._bm25.add(plain)

    def clear(self) -> None:
        self._bm25.clear()


def _dedup_max(lists: list[list[ScoredChunk]]) -> list[ScoredChunk]:
    best: dict[str, ScoredChunk] = {}
    for ranked in lists:
        for c in ranked:
            if c.id not in best or c.score > best[c.id].score:
                best[c.id] = c
    return sorted(best.values(), key=lambda c: c.score, reverse=True)


def _apply_filters(
    chunks: list[ScoredChunk], filters: MetadataFilter | None
) -> list[ScoredChunk]:
    if not filters:
        return chunks
    result = []
    for c in chunks:
        if filters.topic and c.metadata.get("topic") != filters.topic:
            continue
        year = c.metadata.get("year")
        if filters.year_from and year and int(year) < filters.year_from:
            continue
        if filters.year_to and year and int(year) > filters.year_to:
            continue
        result.append(c)
    return result
