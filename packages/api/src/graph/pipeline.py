from __future__ import annotations
import time
from dataclasses import asdict
from typing import Any, AsyncGenerator
from langgraph.graph import StateGraph, START, END
from ..config import AppConfig
from ..embeddings.base import EmbeddingProvider
from ..store.base import VectorStore
from ..rerank.base import RerankProvider
from ..search.retriever import HybridRetriever
from ..types import SourceDocument, EmbeddedChunk, QueryTimings
from .state import RagState
from .nodes import (
    make_expand_node,
    make_retrieve_node,
    make_rerank_node,
    make_ground_node,
    make_generate_node,
)


class RagGraph:
    def __init__(
        self,
        embedder: EmbeddingProvider,
        store: VectorStore,
        reranker: RerankProvider,
        config: AppConfig,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._reranker = reranker
        self._config = config
        self._retriever = HybridRetriever(
            embedder=embedder,
            store=store,
            dense_top_k=config.search.dense_top_k,
            sparse_top_k=config.search.sparse_top_k,
            fused_top_k=config.search.fused_top_k,
            rrf_k=config.search.rrf_k,
        )
        self._graph = _build_graph(self._retriever, reranker, config)
        self._topic_counts: dict[str, int] = {}

    async def ingest(
        self,
        docs: list[SourceDocument],
        topic_counts: dict[str, int] | None = None,
    ) -> int:
        from ..ingestion.chunker import SemanticChunker
        chunker = SemanticChunker(
            embedder=self._embedder,
            target_tokens=self._config.chunk.target_tokens,
            max_tokens=self._config.chunk.max_tokens,
            similarity_threshold=self._config.chunk.similarity_threshold,
        )

        all_chunks: list[EmbeddedChunk] = []
        for doc in docs:
            chunks = await chunker.chunk(doc)
            if not chunks:
                continue
            texts = [c.text for c in chunks]
            embeddings = await self._embedder.embed(texts)
            for chunk, emb in zip(chunks, embeddings):
                all_chunks.append(
                    EmbeddedChunk(
                        id=chunk.id,
                        doc_id=chunk.doc_id,
                        doc_title=chunk.doc_title,
                        chunk_index=chunk.chunk_index,
                        text=chunk.text,
                        start_offset=chunk.start_offset,
                        end_offset=chunk.end_offset,
                        embedding=emb,
                        page=chunk.page,
                        metadata=chunk.metadata,
                    )
                )

        await self._retriever.ingest(all_chunks)
        if topic_counts:
            for topic, count in topic_counts.items():
                self._topic_counts[topic] = self._topic_counts.get(topic, 0) + count
        return len(all_chunks)

    async def query_stream(
        self,
        query: str,
        mode: str = "hybrid+rerank",
        expand: bool = False,
        filters: dict[str, Any] | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        t_start = time.perf_counter()

        initial: RagState = {
            "query": query,
            "mode": mode,
            "expand": expand,
            "filters": filters,
            "expanded_queries": [],
            "retrieved_chunks": [],
            "citations": [],
            "answer": "",
            "timings": {},
            "llm_generated": False,
            "error": None,
        }

        yield {"type": "status", "message": "Retrieving documents…"}

        # stream_mode="updates" yields {node_name: {state_key: value, ...}} per step
        accumulated: dict[str, Any] = {}
        async for event in self._graph.astream(initial, stream_mode="updates"):
            for node_name, update in event.items():
                accumulated.update(update)
                if node_name == "retrieve":
                    yield {"type": "status", "message": "Ranking results…"}
                elif node_name == "rerank":
                    yield {"type": "status", "message": "Generating answer…"}
                elif node_name == "generate":
                    yield {"type": "status", "message": "Done."}

        final_state = {**initial, **accumulated}

        citations = final_state.get("citations", [])
        retrieved = final_state.get("retrieved_chunks", [])
        raw_timings = final_state.get("timings", {})
        timings = QueryTimings(
            embed_ms=raw_timings.get("embedMs", 0),
            dense_search_ms=raw_timings.get("denseSearchMs", 0),
            sparse_search_ms=raw_timings.get("sparseSearchMs", 0),
            fusion_ms=raw_timings.get("fusionMs", 0),
            rerank_ms=raw_timings.get("rerankMs", 0),
            llm_ms=raw_timings.get("llmMs", 0),
            total_ms=(time.perf_counter() - t_start) * 1000,
        )

        yield {
            "type": "sources",
            "citations": citations,
            "results": retrieved,
            "timings": timings.to_dict(),
        }

        answer = final_state.get("answer", "")
        for char in answer:
            yield {"type": "token", "text": char}

        yield {
            "type": "done",
            "query": query,
            "answer": answer,
            "citations": citations,
            "results": retrieved,
            "timings": timings.to_dict(),
            "mode": mode,
            "llmGenerated": final_state.get("llm_generated", False),
            "expandedQueries": final_state.get("expanded_queries", []),
        }

    async def chunk_count(self) -> int:
        return await self._store.count()

    def topic_counts(self) -> dict[str, int]:
        return dict(self._topic_counts)


def _route_after_start(state: RagState) -> str:
    return "expand_query" if state.get("expand") else "retrieve"


def _route_after_retrieve(state: RagState) -> str:
    return "rerank" if state.get("mode") == "hybrid+rerank" else "ground"


def _build_graph(
    retriever: HybridRetriever,
    reranker: RerankProvider,
    config: AppConfig,
):
    builder = StateGraph(RagState)

    builder.add_node("expand_query", make_expand_node(config))
    builder.add_node("retrieve", make_retrieve_node(retriever, config))
    builder.add_node("rerank", make_rerank_node(reranker, config))
    builder.add_node("ground", make_ground_node())
    builder.add_node("generate", make_generate_node(config))

    builder.add_conditional_edges(START, _route_after_start)
    builder.add_edge("expand_query", "retrieve")
    builder.add_conditional_edges("retrieve", _route_after_retrieve)
    builder.add_edge("rerank", "ground")
    builder.add_edge("ground", "generate")
    builder.add_edge("generate", END)

    return builder.compile()


def create_rag_graph(config: AppConfig) -> RagGraph:
    from ..embeddings.transformer import TransformerEmbedder
    from ..embeddings.hashing import HashingEmbedder
    from ..store.qdrant import QdrantStore
    from ..store.memory import MemoryStore
    from ..rerank.cross_encoder import CrossEncoderReranker
    from ..rerank.lexical import LexicalReranker

    embedder = (
        TransformerEmbedder()
        if config.embedding_provider == "transformer"
        else HashingEmbedder()
    )
    store = (
        QdrantStore(url=config.qdrant_url, collection=config.qdrant_collection)
        if config.vector_store == "qdrant"
        else MemoryStore()
    )
    reranker = (
        CrossEncoderReranker()
        if config.rerank_provider == "transformer"
        else LexicalReranker()
    )

    return RagGraph(embedder=embedder, store=store, reranker=reranker, config=config)
