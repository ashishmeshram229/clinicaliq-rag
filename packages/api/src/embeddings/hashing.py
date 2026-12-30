from __future__ import annotations
import hashlib
import math
from .base import EmbeddingProvider

DIMENSION = 384


class HashingEmbedder(EmbeddingProvider):
    name = "hashing"
    dimension = DIMENSION

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [_hash_embed(t) for t in texts]


def _hash_embed(text: str) -> list[float]:
    vec = [0.0] * DIMENSION
    words = text.lower().split()
    for word in words:
        digest = hashlib.sha256(word.encode()).digest()
        for i in range(0, min(len(digest), DIMENSION * 4), 4):
            idx = (i // 4) % DIMENSION
            val = int.from_bytes(digest[i : i + 4], "little", signed=True)
            vec[idx] += val / 2_147_483_648.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]
