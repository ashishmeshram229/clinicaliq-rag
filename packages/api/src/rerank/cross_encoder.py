from __future__ import annotations
import asyncio
from functools import lru_cache
from sentence_transformers import CrossEncoder
from .base import RerankProvider
from ..types import Chunk

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def _load_model() -> CrossEncoder:
    return CrossEncoder(MODEL_NAME)


class CrossEncoderReranker(RerankProvider):
    name = "transformer"

    def __init__(self) -> None:
        self._model: CrossEncoder | None = None

    async def _ensure_loaded(self) -> CrossEncoder:
        if self._model is None:
            loop = asyncio.get_event_loop()
            self._model = await loop.run_in_executor(None, _load_model)
        return self._model

    async def rerank(
        self, query: str, candidates: list[Chunk]
    ) -> list[tuple[Chunk, float]]:
        if not candidates:
            return []
        model = await self._ensure_loaded()
        pairs = [[query, c.text] for c in candidates]
        loop = asyncio.get_event_loop()
        scores = await loop.run_in_executor(None, lambda: model.predict(pairs))
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [(chunk, float(score)) for chunk, score in ranked]
