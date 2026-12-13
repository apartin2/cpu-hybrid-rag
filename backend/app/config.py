from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env.local", extra="ignore")

    # API / security
    api_key: str = "change-me"
    cors_origins: str = "http://localhost:3000"  # comma-separated allowlist, no wildcard
    max_upload_bytes: int = 50 * 1024 * 1024

    # Storage
    data_dir: Path = Path("./data")
    vector_store: str = "local"  # local | qdrant | pgvector (last two are stubs)

    # Embeddings (CPU / ONNX)
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # OCR tiering
    tesseract_cmd: str = ""  # optional full path to tesseract binary (default: from PATH)
    ocr_min_confidence: float = 60.0  # mean Tesseract confidence (0-100)
    ocr_min_chars: int = 20
    llm_fallback_enabled: bool = True

    # LLM provider
    llm_provider: str = "gemini"  # gemini | none  (bedrock adapter: TODO)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    # Retrieval
    pdf_layout_mode: str = "text"  # text (fast) | markdown (pymupdf4llm layout + heading breadcrumbs)
    chunk_chars: int = 1200
    chunk_overlap: int = 150
    rrf_k: int = 60
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
