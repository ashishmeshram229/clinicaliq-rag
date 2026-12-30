from __future__ import annotations
from typing import Literal, Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ChunkConfig(BaseSettings):
    target_tokens: int = Field(220, alias="CHUNK_TARGET_TOKENS")
    max_tokens: int = Field(400, alias="CHUNK_MAX_TOKENS")
    similarity_threshold: float = Field(0.55, alias="CHUNK_SIMILARITY_THRESHOLD")

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)


class SearchConfig(BaseSettings):
    dense_top_k: int = Field(25, alias="DENSE_TOP_K")
    sparse_top_k: int = Field(25, alias="SPARSE_TOP_K")
    fused_top_k: int = Field(20, alias="FUSED_TOP_K")
    final_top_k: int = Field(5, alias="FINAL_TOP_K")
    rrf_k: int = Field(60, alias="RRF_K")

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)


class LLMConfig(BaseSettings):
    api_key: Optional[str] = Field(None, alias="ANTHROPIC_API_KEY")
    model: str = Field("claude-sonnet-4-6", alias="LLM_MODEL")
    expand_model: str = Field("claude-haiku-4-5-20251001", alias="LLM_EXPAND_MODEL")
    max_tokens: int = Field(1024, alias="LLM_MAX_TOKENS")

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)


class AppConfig(BaseSettings):
    port: int = Field(8080, alias="PORT")
    log_level: str = Field("info", alias="LOG_LEVEL")

    embedding_provider: Literal["transformer", "hashing"] = Field(
        "transformer", alias="EMBEDDING_PROVIDER"
    )
    rerank_provider: Literal["transformer", "lexical"] = Field(
        "transformer", alias="RERANK_PROVIDER"
    )
    vector_store: Literal["qdrant", "memory"] = Field("memory", alias="VECTOR_STORE")

    qdrant_url: str = Field("http://localhost:6333", alias="QDRANT_URL")
    qdrant_collection: str = Field("rag_chunks", alias="QDRANT_COLLECTION")

    rate_limit_window_ms: int = Field(60_000, alias="RATE_LIMIT_WINDOW_MS")
    rate_limit_max: int = Field(60, alias="RATE_LIMIT_MAX")

    chunk: ChunkConfig = Field(default_factory=ChunkConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)


_config: Optional[AppConfig] = None


def get_config() -> AppConfig:
    global _config
    if _config is None:
        _config = AppConfig()
    return _config
