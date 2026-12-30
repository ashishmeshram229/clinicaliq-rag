from __future__ import annotations
from abc import ABC, abstractmethod
from ..types import EmbeddedChunk, ScoredChunk


class VectorStore(ABC):
    name: str

    @abstractmethod
    async def init(self, dimension: int) -> None:
        ...

    @abstractmethod
    async def upsert(self, chunks: list[EmbeddedChunk]) -> None:
        ...

    @abstractmethod
    async def search(self, vector: list[float], top_k: int) -> list[ScoredChunk]:
        ...

    @abstractmethod
    async def clear(self) -> None:
        ...

    @abstractmethod
    async def count(self) -> int:
        ...
