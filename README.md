# cpu-hybrid-rag

CPU-only, low-latency **hybrid RAG** (dense + BM25 fused with RRF) with **tiered OCR**:
Tesseract first, vision-LLM fallback (Gemini by default, provider-agnostic) only for images it can't read.

```
PDF/DOCX/HTML/image → parse → images → Tesseract ─(low confidence)→ LLM (caption/text/tags)
                                  ↓ chunk + metadata (page, source=text|ocr|llm, confidence)
                     ┌────────────┴────────────┐
                 dense (ONNX bge-small)      BM25      (parallel)
                     └────────── RRF ──────────┘ → hits (+ optional LLM answer)
```

## Quickstart
```bash
cp .env.example .env.local     # set API_KEY and GEMINI_API_KEY
docker compose up --build      # backend on :8000
curl -H "x-api-key: $API_KEY" -F file=@some.pdf localhost:8000/ingest
curl -H "x-api-key: $API_KEY" -H "content-type: application/json" \
     -d '{"query":"what is multi-head attention?","top_k":5}' localhost:8000/query
```

Local dev: `cd backend && uv python install 3.12 && uv sync && uv run pytest && uv run uvicorn app.main:app --reload`
(needs Tesseract installed for OCR outside Docker).

## Design
- 50 MB upload cap (streamed, early abort), magic-byte type detection, CORS allowlist, API-key auth (held by the Next.js BFF).
- Remote `<img>` URLs in HTML are never fetched (SSRF safety); only inline data URIs.
- OCR/LLM results cached by image hash; LLM calls bounded by a semaphore.
- Storage: see [ADR 0001](docs/decisions/0001-local-index.md).
- LLM providers implement `LLMProvider` (`app/llm/base.py`); Bedrock adapter is a TODO.

## Status / roadmap
- [x] Backend: 19 tests (fusion, chunking, type detection, PDF/DOCX/HTML parsing, OCR tiering with a fake LLM, API auth/limits/CORS/hybrid query)
- [x] Next.js UI + BFF (`frontend/`): login, upload, search; typechecks and builds. Not yet run against a live backend.
- [ ] Real Gemini call not yet tested (needs `GEMINI_API_KEY`); Docker build not yet tested
- [ ] Eval harness: recall@k, MRR, p50/p95 latency for BM25 vs dense vs hybrid
- [ ] Cost comparison: OCR-only vs LLM-only vs tiered
- [ ] Bedrock adapter, Qdrant/pgvector stores, reranker, sample corpus (`scripts/fetch_samples.py`)
