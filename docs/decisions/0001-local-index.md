# ADR 0001: Local embedded index on a volume

**Status:** accepted

- Index = NumPy vectors + chunk JSONL persisted in `/data` (Docker volume); BM25 rebuilt at load/add.
- Image contains code + embedding model weights only. No external DB needed for `docker compose up`.
- `HybridStore` protocol allows Qdrant/pgvector backends (stubbed) via `VECTOR_STORE`.
- Trade-off: brute-force cosine and full BM25 rebuild per ingest — fine for thousands to ~100k chunks.
