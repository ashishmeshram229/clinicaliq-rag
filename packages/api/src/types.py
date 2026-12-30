from __future__ import annotations
from typing import Any, Literal, Optional
from dataclasses import dataclass, field
from pydantic import BaseModel, Field

QueryMode = Literal["baseline", "hybrid", "hybrid+rerank"]


@dataclass
class SourceDocument:
    id: str
    title: str
    path: str
    mime_type: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    id: str
    doc_id: str
    doc_title: str
    chunk_index: int
    text: str
    start_offset: int
    end_offset: int
    page: Optional[int] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EmbeddedChunk:
    id: str
    doc_id: str
    doc_title: str
    chunk_index: int
    text: str
    start_offset: int
    end_offset: int
    embedding: list[float]
    page: Optional[int] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScoredChunk:
    id: str
    doc_id: str
    doc_title: str
    chunk_index: int
    text: str
    start_offset: int
    end_offset: int
    score: float
    page: Optional[int] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)


@dataclass
class Citation:
    chunk_id: str
    doc_id: str
    doc_title: str
    snippet: str
    score: float
    grounded: bool
    page: Optional[int] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryTimings:
    embed_ms: float = 0.0
    dense_search_ms: float = 0.0
    sparse_search_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    llm_ms: float = 0.0
    total_ms: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "embedMs": self.embed_ms,
            "denseSearchMs": self.dense_search_ms,
            "sparseSearchMs": self.sparse_search_ms,
            "fusionMs": self.fusion_ms,
            "rerankMs": self.rerank_ms,
            "llmMs": self.llm_ms,
            "totalMs": self.total_ms,
        }


@dataclass
class MetadataFilter:
    topic: Optional[str] = None
    year_from: Optional[int] = None
    year_to: Optional[int] = None


# ── Pydantic request / response models ──────────────────────────────────────

class MetadataFilterModel(BaseModel):
    topic: Optional[str] = None
    year_from: Optional[int] = Field(None, alias="yearFrom")
    year_to: Optional[int] = Field(None, alias="yearTo")

    model_config = {"populate_by_name": True}


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    mode: QueryMode = "hybrid+rerank"
    expand: bool = False
    filters: Optional[MetadataFilterModel] = None


class IngestRequest(BaseModel):
    paths: Optional[list[str]] = None
    directory: Optional[str] = None
    source: Optional[Literal["pubmed", "sample"]] = None


class QueryResponse(BaseModel):
    query: str
    answer: str
    citations: list[dict[str, Any]]
    results: list[dict[str, Any]]
    timings: dict[str, float]
    mode: str
    llm_generated: bool
    expanded_queries: Optional[list[str]] = None


class IngestResponse(BaseModel):
    ingested_docs: int = Field(..., alias="ingestedDocs")
    chunk_count: int = Field(..., alias="chunkCount")
    topic_counts: Optional[dict[str, int]] = Field(None, alias="topicCounts")

    model_config = {"populate_by_name": True}
