from __future__ import annotations
import structlog
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from .routes import router
from ..config import get_config
from ..graph.pipeline import create_rag_graph

log = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = get_config()
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(
            {"debug": 10, "info": 20, "warning": 30, "error": 40}.get(
                config.log_level.lower(), 20
            )
        )
    )
    log.info("starting ClinicalIQ RAG API", port=config.port)
    pipeline = create_rag_graph(config)
    await pipeline._store.init(pipeline._embedder.dimension)
    app.state.pipeline = pipeline
    log.info("pipeline ready", vector_store=config.vector_store, embedder=config.embedding_provider)
    yield
    log.info("shutting down")


def create_app() -> FastAPI:
    config = get_config()
    app = FastAPI(title="ClinicalIQ RAG API", version="2.0.0", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)

    @app.exception_handler(Exception)
    async def generic_handler(request: Request, exc: Exception):
        log.error("unhandled exception", path=request.url.path, error=str(exc))
        return JSONResponse(status_code=500, content={"error": str(exc)})

    return app


app = create_app()
