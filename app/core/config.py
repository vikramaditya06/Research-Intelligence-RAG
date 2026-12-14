from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str = "postgresql+psycopg://rag:rag@localhost:5432/research_rag"
    openai_api_key: str = ""
    gemini_api_key: str = ""
    api_access_token: str = ""  # Server-to-server token for protected API routes.
    upload_token_secret: str = ""  # Shared HMAC secret for short-lived browser-to-API uploads.
    web_origin: str = ""  # Exact production Vercel origin allowed to upload directly.
    app_env: str = "development"
    openai_base_url: str | None = None
    llm_model: str = "gemini-4-hydrogen"
    embedding_model: str = "gemini-embedding-2"
    embedding_dimension: int = 1536
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    enable_reranker: bool = True
    chunk_size: int = 900
    chunk_overlap: int = 120
    parent_size: int = 1800
    top_k_vector: int = 12
    top_k_bm25: int = 12
    default_top_k: int = Field(default=8, validation_alias=AliasChoices("DEFAULT_TOP_K", "TOP_K_RERANK"))
    retrieval_candidate_k: int = 24
    max_upload_bytes: int = 50 * 1024 * 1024
    max_pages: int = 500
    embedding_batch_size: int = 64
    data_dir: str = "data/documents"
    enable_ocr: bool = False
    ocr_min_chars: int = 80
    ocr_max_pixels: int = 20_000_000
    ocr_timeout_seconds: int = 30
    # Free-tier-friendly defaults: one mandatory answer-generation call per query.
    # Expensive optional chat stages can be enabled explicitly when desired.
    enable_multi_query: bool = False
    enable_compression: bool = False
    enable_citation_audit: bool = False
    gemini_free_tier_mode: bool = True
    llm_timeout_seconds: int = 45
    llm_max_attempts: int = 2

    @property
    def api_key(self) -> str:
        """Return the configured OpenAI-compatible provider key."""
        return self.openai_api_key or self.gemini_api_key

    @field_validator(
        "chunk_size", "parent_size", "top_k_vector", "top_k_bm25",
        "retrieval_candidate_k", "embedding_batch_size", "max_upload_bytes", "max_pages",
        "default_top_k", "ocr_max_pixels", "ocr_timeout_seconds",
        "llm_timeout_seconds", "llm_max_attempts",
    )
    @classmethod
    def validate_positive_settings(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("This setting must be greater than zero")
        return value

    @field_validator("chunk_overlap", "ocr_min_chars")
    @classmethod
    def validate_non_negative_settings(cls, value: int) -> int:
        if value < 0:
            raise ValueError("This setting cannot be negative")
        return value

    @model_validator(mode="after")
    def validate_chunk_configuration(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.parent_size < self.chunk_size:
            raise ValueError("PARENT_SIZE must be greater than or equal to CHUNK_SIZE")
        return self

    @field_validator("embedding_dimension")
    @classmethod
    def validate_embedding_dimension(cls, value: int) -> int:
        # The Alembic schema is intentionally fixed at 1536 dimensions to keep
        # migrations deterministic. Fail fast rather than allowing an env
        # override to create an ORM/database dimension mismatch.
        if value != 1536:
            raise ValueError("EMBEDDING_DIMENSION must be 1536 for the current database schema")
        return value

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)


settings = Settings()
