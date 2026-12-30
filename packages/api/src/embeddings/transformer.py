from __future__ import annotations
import asyncio
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from .base import EmbeddingProvider

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _load_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)


class TransformerEmbedder(EmbeddingProvider):
    name = "transformer"
    dimension = 384

    def __init__(self) -> None:
        self._model: SentenceTransformer | None = None

    async def _ensure_loaded(self) -> SentenceTransformer:
        if self._model is None:
            loop = asyncio.get_event_loop()
            self._model = await loop.run_in_executor(None, _load_model)
        return self._model

    async def embed(self, texts: list[str]) -> list[list[float]]:
        model = await self._ensure_loaded()
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None, lambda: model.encode(texts, normalize_embeddings=True)
        )
        return [emb.tolist() for emb in embeddings]
