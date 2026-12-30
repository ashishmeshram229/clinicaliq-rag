from __future__ import annotations
import re
import uuid
from ..types import SourceDocument, Chunk

CHARS_PER_TOKEN = 4


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p.strip()]


def _cosine(a: list[float], b: list[float]) -> float:
    import math
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


class SemanticChunker:
    def __init__(
        self,
        embedder=None,
        target_tokens: int = 220,
        max_tokens: int = 400,
        similarity_threshold: float = 0.55,
    ) -> None:
        self._embedder = embedder
        self._target_tokens = target_tokens
        self._max_tokens = max_tokens
        self._similarity_threshold = similarity_threshold

    async def chunk(self, doc: SourceDocument) -> list[Chunk]:
        sentences = _split_sentences(doc.text)
        if not sentences:
            return []

        if self._embedder is None:
            return self._fixed_chunk(doc, sentences)

        try:
            embeddings = await self._embedder.embed(sentences)
            return self._semantic_chunk(doc, sentences, embeddings)
        except Exception:
            return self._fixed_chunk(doc, sentences)

    def _semantic_chunk(
        self,
        doc: SourceDocument,
        sentences: list[str],
        embeddings: list[list[float]],
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        current_sents: list[str] = []
        current_embs: list[list[float]] = []
        offset = 0

        def _avg(embs: list[list[float]]) -> list[float]:
            if not embs:
                return []
            dim = len(embs[0])
            avg = [0.0] * dim
            for e in embs:
                for i, v in enumerate(e):
                    avg[i] += v
            n = len(embs)
            return [v / n for v in avg]

        def _flush(sents: list[str], start: int) -> Chunk:
            text = " ".join(sents)
            return Chunk(
                id=str(uuid.uuid4()),
                doc_id=doc.id,
                doc_title=doc.title,
                chunk_index=len(chunks),
                text=text,
                start_offset=start,
                end_offset=start + len(text),
                metadata=doc.metadata,
            )

        char_offset = 0
        chunk_start = 0

        for sent, emb in zip(sentences, embeddings):
            current_tokens = _estimate_tokens(" ".join(current_sents + [sent]))
            centroid = _avg(current_embs)
            sim = _cosine(centroid, emb) if centroid else 1.0

            split = (
                current_tokens > self._max_tokens
                or (
                    current_tokens > self._target_tokens
                    and sim < self._similarity_threshold
                )
            )

            if split and current_sents:
                chunks.append(_flush(current_sents, chunk_start))
                chunk_start = char_offset
                current_sents = []
                current_embs = []

            current_sents.append(sent)
            current_embs.append(emb)
            char_offset += len(sent) + 1

        if current_sents:
            chunks.append(_flush(current_sents, chunk_start))

        return chunks

    def _fixed_chunk(self, doc: SourceDocument, sentences: list[str]) -> list[Chunk]:
        chunks: list[Chunk] = []
        current: list[str] = []
        char_offset = 0
        chunk_start = 0

        for sent in sentences:
            current_tokens = _estimate_tokens(" ".join(current + [sent]))
            if current_tokens > self._max_tokens and current:
                text = " ".join(current)
                chunks.append(
                    Chunk(
                        id=str(uuid.uuid4()),
                        doc_id=doc.id,
                        doc_title=doc.title,
                        chunk_index=len(chunks),
                        text=text,
                        start_offset=chunk_start,
                        end_offset=chunk_start + len(text),
                        metadata=doc.metadata,
                    )
                )
                chunk_start = char_offset
                current = []
            current.append(sent)
            char_offset += len(sent) + 1

        if current:
            text = " ".join(current)
            chunks.append(
                Chunk(
                    id=str(uuid.uuid4()),
                    doc_id=doc.id,
                    doc_title=doc.title,
                    chunk_index=len(chunks),
                    text=text,
                    start_offset=chunk_start,
                    end_offset=chunk_start + len(text),
                    metadata=doc.metadata,
                )
            )
        return chunks
