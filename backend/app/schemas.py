from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    doc_id: str
    filename: str
    kind: str
    chunks: int
    ocr_images: int
    llm_fallback_images: int


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: str = Field(default="hybrid", pattern="^(hybrid|dense|bm25)$")
    rerank: bool = False
    answer: bool = False  # also generate an LLM answer from the hits


class Hit(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    page: int | None
    text: str
    score: float
    source: str  # text | ocr | llm
    sources_matched: list[str]  # which retrievers contributed: dense, bm25


class QueryResponse(BaseModel):
    hits: list[Hit]
    answer: str | None = None
    latency_ms: dict[str, float]
