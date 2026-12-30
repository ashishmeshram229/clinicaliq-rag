from __future__ import annotations
import json
import time
from typing import Any, AsyncGenerator
from fastapi import APIRouter, Depends, HTTPException, Request
from sse_starlette.sse import EventSourceResponse
from ..types import QueryRequest, IngestRequest, QueryResponse, IngestResponse
from ..config import get_config
from ..graph.pipeline import RagGraph

router = APIRouter(prefix="/api")


def _get_pipeline(request: Request) -> RagGraph:
    return request.app.state.pipeline


# ── Health ───────────────────────────────────────────────────────────────────

@router.get("/health")
async def health(pipeline: RagGraph = Depends(_get_pipeline)):
    count = await pipeline.chunk_count()
    cfg = pipeline._config.llm
    return {
        "status": "ok",
        "corpusSize": count,
        "topicCounts": pipeline.topic_counts(),
        "llmEnabled": bool(cfg.api_key),
        "llmModel": cfg.model if cfg.api_key else None,
    }


# ── Documents ────────────────────────────────────────────────────────────────

@router.get("/documents")
async def documents(pipeline: RagGraph = Depends(_get_pipeline)):
    count = await pipeline.chunk_count()
    return {"chunkCount": count, "topicCounts": pipeline.topic_counts()}


# ── Ingest ───────────────────────────────────────────────────────────────────

@router.post("/ingest")
async def ingest(
    body: IngestRequest,
    request: Request,
    pipeline: RagGraph = Depends(_get_pipeline),
):
    from ..ingestion.loaders import load_documents
    from ..ingestion.pubmed import load_pubmed_directory

    docs = []
    topic_counts: dict[str, int] = {}

    if body.source == "pubmed":
        from pathlib import Path
        data_dir = str(Path("/app/data/pubmed"))
        docs, topic_counts = load_pubmed_directory(data_dir)
    elif body.source == "sample":
        from ..types import SourceDocument
        import uuid
        docs = [
            SourceDocument(
                id=str(uuid.uuid4()),
                title="Sample Medical Document",
                path="sample",
                mime_type="text/plain",
                text=(
                    "Aspirin is a nonsteroidal anti-inflammatory drug used to treat pain, "
                    "fever, and inflammation. It is also used as an antiplatelet agent to "
                    "reduce the risk of heart attacks and strokes. The mechanism of action "
                    "involves inhibition of cyclooxygenase enzymes COX-1 and COX-2."
                ),
            )
        ]
    elif body.paths:
        docs = load_documents(body.paths)
    elif body.directory:
        from pathlib import Path
        p = Path(body.directory)
        if not p.exists():
            raise HTTPException(status_code=400, detail="Directory not found")
        all_paths = list(p.rglob("*.pdf")) + list(p.rglob("*.md")) + list(p.rglob("*.txt"))
        docs = load_documents([str(f) for f in all_paths])

    if not docs:
        raise HTTPException(status_code=400, detail="No documents to ingest")

    chunk_count = await pipeline.ingest(docs, topic_counts or None)
    return IngestResponse(
        ingestedDocs=len(docs),
        chunkCount=chunk_count,
        topicCounts=topic_counts or None,
    )


# ── Query (synchronous) ──────────────────────────────────────────────────────

@router.post("/query")
async def query(
    body: QueryRequest,
    pipeline: RagGraph = Depends(_get_pipeline),
):
    filters = body.filters.model_dump(by_alias=False) if body.filters else None
    result: dict[str, Any] = {}
    async for event in pipeline.query_stream(
        body.query, mode=body.mode, expand=body.expand, filters=filters
    ):
        if event["type"] == "done":
            result = event
            break

    return QueryResponse(
        query=result.get("query", body.query),
        answer=result.get("answer", ""),
        citations=result.get("citations", []),
        results=result.get("results", []),
        timings=result.get("timings", {}),
        mode=result.get("mode", body.mode),
        llm_generated=result.get("llmGenerated", False),
        expanded_queries=result.get("expandedQueries"),
    )


# ── Query (streaming SSE) ────────────────────────────────────────────────────

@router.post("/query/stream")
async def query_stream(
    body: QueryRequest,
    pipeline: RagGraph = Depends(_get_pipeline),
):
    filters = body.filters.model_dump(by_alias=False) if body.filters else None

    async def event_generator() -> AsyncGenerator[dict[str, Any], None]:
        async for event in pipeline.query_stream(
            body.query, mode=body.mode, expand=body.expand, filters=filters
        ):
            # Keep "type" inside the JSON — the frontend reads `data:` lines
            # and parses the full JSON (including type) rather than the SSE event field.
            yield {"data": json.dumps(event)}

    return EventSourceResponse(event_generator())
