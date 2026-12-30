from __future__ import annotations
import re
from rank_bm25 import BM25Okapi
from ..types import Chunk, ScoredChunk


def _tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1]


class BM25Index:
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._bm25: BM25Okapi | None = None

    def add(self, chunks: list[Chunk]) -> None:
        self._chunks.extend(chunks)
        self._rebuild()

    def _rebuild(self) -> None:
        if not self._chunks:
            self._bm25 = None
            return
        corpus = [_tokenize(c.text) for c in self._chunks]
        self._bm25 = BM25Okapi(corpus, k1=1.5, b=0.75)

    def search(self, query: str, top_k: int) -> list[ScoredChunk]:
        if not self._bm25 or not self._chunks:
            return []
        tokens = _tokenize(query)
        raw_scores = self._bm25.get_scores(tokens)
        indexed = sorted(
            enumerate(raw_scores), key=lambda x: x[1], reverse=True
        )[:top_k]
        results = []
        for idx, score in indexed:
            if score <= 0:
                continue
            c = self._chunks[idx]
            results.append(
                ScoredChunk(
                    id=c.id,
                    doc_id=c.doc_id,
                    doc_title=c.doc_title,
                    chunk_index=c.chunk_index,
                    text=c.text,
                    start_offset=c.start_offset,
                    end_offset=c.end_offset,
                    page=c.page,
                    metadata=c.metadata,
                    score=float(score),
                    scores={"sparse": float(score)},
                )
            )
        return results

    def clear(self) -> None:
        self._chunks.clear()
        self._bm25 = None
