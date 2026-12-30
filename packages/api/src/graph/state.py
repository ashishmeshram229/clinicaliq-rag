from __future__ import annotations
from typing import Any, Optional
from typing_extensions import TypedDict


class RagState(TypedDict, total=False):
    query: str
    mode: str
    expand: bool
    filters: Optional[dict[str, Any]]

    expanded_queries: list[str]
    retrieved_chunks: list[dict[str, Any]]
    citations: list[dict[str, Any]]

    answer: str
    timings: dict[str, float]
    llm_generated: bool
    error: Optional[str]
