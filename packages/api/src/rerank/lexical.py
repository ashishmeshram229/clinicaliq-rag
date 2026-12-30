from __future__ import annotations
import re
from .base import RerankProvider
from ..types import Chunk


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1}


class LexicalReranker(RerankProvider):
    name = "lexical"

    async def rerank(
        self, query: str, candidates: list[Chunk]
    ) -> list[tuple[Chunk, float]]:
        q_tokens = _tokens(query)
        scored = []
        for chunk in candidates:
            c_tokens = _tokens(chunk.text)
            overlap = len(q_tokens & c_tokens)
            score = overlap / len(q_tokens) if q_tokens else 0.0
            scored.append((chunk, score))
        return sorted(scored, key=lambda x: x[1], reverse=True)
