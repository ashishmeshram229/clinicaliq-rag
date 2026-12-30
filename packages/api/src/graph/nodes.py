from __future__ import annotations
import time
from dataclasses import asdict
from typing import Any
from ..types import MetadataFilter, ScoredChunk, Chunk
from ..search.retriever import HybridRetriever
from ..rerank.base import RerankProvider
from ..citation.grounding import build_citations
from ..llm.expander import expand_query
from ..config import AppConfig
from .state import RagState


def _chunk_to_dict(c: ScoredChunk) -> dict[str, Any]:
    return {
        "id": c.id,
        "docId": c.doc_id,
        "docTitle": c.doc_title,
        "chunkIndex": c.chunk_index,
        "text": c.text,
        "startOffset": c.start_offset,
        "endOffset": c.end_offset,
        "score": c.score,
        "scores": c.scores,
        "page": c.page,
        "metadata": c.metadata,
    }


def _scored_from_dict(d: dict[str, Any]) -> ScoredChunk:
    return ScoredChunk(
        id=d["id"],
        doc_id=d["docId"],
        doc_title=d["docTitle"],
        chunk_index=d["chunkIndex"],
        text=d["text"],
        start_offset=d["startOffset"],
        end_offset=d["endOffset"],
        score=d["score"],
        page=d.get("page"),
        metadata=d.get("metadata", {}),
        scores=d.get("scores", {}),
    )


def _chunk_from_scored(c: ScoredChunk) -> Chunk:
    return Chunk(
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


def make_expand_node(config: AppConfig):
    async def expand_query_node(state: RagState) -> dict:
        query = state["query"]
        queries = await expand_query(query, config.llm)
        return {"expanded_queries": queries}
    return expand_query_node


def make_retrieve_node(retriever: HybridRetriever, config: AppConfig):
    async def retrieve_node(state: RagState) -> dict:
        queries = state.get("expanded_queries") or [state["query"]]
        mode = state.get("mode", "hybrid")
        raw_filters = state.get("filters")
        filters: MetadataFilter | None = None
        if raw_filters:
            filters = MetadataFilter(
                topic=raw_filters.get("topic"),
                year_from=raw_filters.get("yearFrom") or raw_filters.get("year_from"),
                year_to=raw_filters.get("yearTo") or raw_filters.get("year_to"),
            )

        bm25_mode = "baseline" if mode == "baseline" else "hybrid"
        result = await retriever.retrieve(
            queries,
            mode=bm25_mode,
            top_k=config.search.fused_top_k,
            filters=filters,
        )

        timings = {
            "embedMs": result.embed_ms,
            "denseSearchMs": result.dense_search_ms,
            "sparseSearchMs": result.sparse_search_ms,
            "fusionMs": result.fusion_ms,
        }
        chunks = [_chunk_to_dict(c) for c in result.results]
        return {"retrieved_chunks": chunks, "timings": timings}

    return retrieve_node


def make_rerank_node(reranker: RerankProvider, config: AppConfig):
    async def rerank_node(state: RagState) -> dict:
        query = state["query"]
        raw = state.get("retrieved_chunks", [])
        candidates = [_scored_from_dict(d) for d in raw]
        plain = [_chunk_from_scored(c) for c in candidates]

        t0 = time.perf_counter()
        ranked = await reranker.rerank(query, plain)
        rerank_ms = (time.perf_counter() - t0) * 1000

        final_k = config.search.final_top_k
        reranked = []
        for chunk, score in ranked[:final_k]:
            d = next(c for c in raw if c["id"] == chunk.id)
            d = {**d, "score": score, "scores": {**d.get("scores", {}), "rerank": score}}
            reranked.append(d)

        existing = state.get("timings", {})
        return {
            "retrieved_chunks": reranked,
            "timings": {**existing, "rerankMs": rerank_ms},
        }

    return rerank_node


def make_ground_node():
    def ground_node(state: RagState) -> dict:
        query = state["query"]
        raw = state.get("retrieved_chunks", [])
        chunks = [_scored_from_dict(d) for d in raw]
        citations = build_citations(query, chunks)
        return {
            "citations": [
                {
                    "chunkId": c.chunk_id,
                    "docId": c.doc_id,
                    "docTitle": c.doc_title,
                    "snippet": c.snippet,
                    "score": c.score,
                    "grounded": c.grounded,
                    "page": c.page,
                    "metadata": c.metadata,
                }
                for c in citations
            ]
        }
    return ground_node


def make_generate_node(config: AppConfig):
    async def generate_node(state: RagState) -> dict:
        from ..types import Citation
        from ..citation.grounding import synthesize_answer
        from ..llm.generator import generate_answer

        query = state["query"]
        raw_citations = state.get("citations", [])
        citations = [
            Citation(
                chunk_id=c["chunkId"],
                doc_id=c["docId"],
                doc_title=c["docTitle"],
                snippet=c["snippet"],
                score=c["score"],
                grounded=c["grounded"],
                page=c.get("page"),
                metadata=c.get("metadata", {}),
            )
            for c in raw_citations
        ]

        t0 = time.perf_counter()
        answer_parts: list[str] = []

        if config.llm.api_key:
            try:
                async for token in generate_answer(query, citations, config.llm):
                    answer_parts.append(token)
                llm_generated = True
            except Exception:
                answer_parts = [synthesize_answer(query, citations)]
                llm_generated = False
        else:
            answer_parts = [synthesize_answer(query, citations)]
            llm_generated = False

        llm_ms = (time.perf_counter() - t0) * 1000
        existing = state.get("timings", {})
        return {
            "answer": "".join(answer_parts),
            "llm_generated": llm_generated,
            "timings": {**existing, "llmMs": llm_ms},
        }

    return generate_node
