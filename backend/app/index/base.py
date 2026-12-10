from typing import Protocol

from ..ingest.pipeline import Chunk


class HybridStore(Protocol):
    """Storage + retrieval contract. `local` is implemented; qdrant/pgvector are stubs."""

    def add(self, chunks: list[Chunk]) -> None: ...

    def search(
        self, query: str, top_k: int, mode: str = "hybrid", rerank: bool = False
    ) -> tuple[list[tuple[Chunk, float, list[str]]], dict]:
        """Returns (hits as (chunk, fused_score, retrievers), per-stage latency in ms)."""
        ...

    def count(self) -> int: ...
