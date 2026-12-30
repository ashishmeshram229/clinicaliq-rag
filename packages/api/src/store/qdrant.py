from __future__ import annotations
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)
from .base import VectorStore
from ..types import EmbeddedChunk, ScoredChunk


class QdrantStore(VectorStore):
    name = "qdrant"

    def __init__(self, url: str, collection: str) -> None:
        self._client = AsyncQdrantClient(url=url)
        self._collection = collection
        self._dimension: int = 0

    async def init(self, dimension: int) -> None:
        self._dimension = dimension
        collections = await self._client.get_collections()
        names = [c.name for c in collections.collections]
        if self._collection not in names:
            await self._client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
            )

    async def upsert(self, chunks: list[EmbeddedChunk]) -> None:
        points = [
            PointStruct(
                id=_stable_id(chunk.id),
                vector=chunk.embedding,
                payload={
                    "id": chunk.id,
                    "doc_id": chunk.doc_id,
                    "doc_title": chunk.doc_title,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                    "start_offset": chunk.start_offset,
                    "end_offset": chunk.end_offset,
                    "page": chunk.page,
                    "metadata": chunk.metadata,
                },
            )
            for chunk in chunks
        ]
        await self._client.upsert(collection_name=self._collection, points=points)

    async def search(self, vector: list[float], top_k: int) -> list[ScoredChunk]:
        results = await self._client.search(
            collection_name=self._collection,
            query_vector=vector,
            limit=top_k,
            with_payload=True,
        )
        chunks = []
        for r in results:
            p = r.payload
            chunks.append(
                ScoredChunk(
                    id=p["id"],
                    doc_id=p["doc_id"],
                    doc_title=p["doc_title"],
                    chunk_index=p["chunk_index"],
                    text=p["text"],
                    start_offset=p["start_offset"],
                    end_offset=p["end_offset"],
                    page=p.get("page"),
                    metadata=p.get("metadata", {}),
                    score=r.score,
                    scores={"dense": r.score},
                )
            )
        return chunks

    async def clear(self) -> None:
        await self._client.delete_collection(self._collection)
        await self.init(self._dimension)

    async def count(self) -> int:
        info = await self._client.get_collection(self._collection)
        return info.points_count or 0


def _stable_id(chunk_id: str) -> int:
    import hashlib
    return int(hashlib.md5(chunk_id.encode()).hexdigest(), 16) % (2**63)
