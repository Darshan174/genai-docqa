from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    app_env: str = Field(default="dev", alias="APP_ENV")
    app_host: str = Field(default="0.0.0.0", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")

    db_dsn: str = Field(
        default="postgresql://docqa:docqa@localhost:5432/docqa", alias="DB_DSN"
    )

    embedding_provider: str = Field(default="local", alias="EMBEDDING_PROVIDER")
    embedding_model: str = Field(default="all-MiniLM-L6-v2", alias="EMBEDDING_MODEL")
    embedding_dim: int = Field(default=384, alias="EMBEDDING_DIM")
    embedding_base_url: str | None = Field(default=None, alias="EMBEDDING_BASE_URL")
    embedding_api_key: str | None = Field(default=None, alias="EMBEDDING_API_KEY")

    llm_provider: str = Field(default="api", alias="LLM_PROVIDER")
    llm_model: str | None = Field(default=None, alias="LLM_MODEL")
    llm_base_url: str | None = Field(default=None, alias="LLM_BASE_URL")
    llm_api_key: str | None = Field(default=None, alias="LLM_API_KEY")

    chunk_size_tokens: int = Field(default=800, alias="CHUNK_SIZE_TOKENS")
    chunk_overlap_tokens: int = Field(default=120, alias="CHUNK_OVERLAP_TOKENS")
    min_chunk_size_tokens: int = Field(default=200, alias="MIN_CHUNK_SIZE_TOKENS")

    top_k: int = Field(default=8, alias="TOP_K")
    max_context_tokens: int = Field(default=3000, alias="MAX_CONTEXT_TOKENS")
    answer_max_tokens: int = Field(default=512, alias="ANSWER_MAX_TOKENS")
    request_timeout_sec: int = Field(default=30, alias="REQUEST_TIMEOUT_SEC")

    log_json: bool = Field(default=True, alias="LOG_JSON")
    metrics_enabled: bool = Field(default=True, alias="METRICS_ENABLED")

    cost_per_1k_input: float | None = Field(default=None, alias="COST_PER_1K_INPUT")
    cost_per_1k_output: float | None = Field(default=None, alias="COST_PER_1K_OUTPUT")


settings = Settings()
