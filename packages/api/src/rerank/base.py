from __future__ import annotations
from abc import ABC, abstractmethod
from ..types import Chunk


class RerankProvider(ABC):
    name: str

    @abstractmethod
    async def rerank(
        self, query: str, candidates: list[Chunk]
    ) -> list[tuple[Chunk, float]]:
        ...
