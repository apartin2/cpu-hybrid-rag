# cpu-hybrid-rag

[![CI](https://github.com/apartin2/cpu-hybrid-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/apartin2/cpu-hybrid-rag/actions/workflows/ci.yml)

CPU-only, low-latency **hybrid RAG** (dense ONNX + BM25 fused with RRF) with **tiered OCR**:
Tesseract first, vision-LLM fallback (Gemini by default, provider-agnostic) only for images OCR cannot read.

```
PDF/DOCX/HTML/image → parse → images → Tesseract ─(low confidence)→ LLM (caption/text/tags)
                                  ↓ chunk + metadata (page, source=text|ocr|llm, confidence)
                     ┌────────────┴────────────┐
                 dense (ONNX bge-small)      BM25      (parallel)
                     └────────── RRF ──────────┘ → hits (+ optional LLM answer)
```

## Quickstart
```bash
cp .env.example .env.local     # set API_KEY and (optionally) GEMINI_API_KEY
docker compose up --build      # backend on :8000, Next.js BFF on :3000
```

Local backend dev:
```bash
cd backend
uv python install 3.12 && uv sync
uv run ruff check app tests eval
uv run pytest -q
uv run python -m eval.run_eval
uv run uvicorn app.main:app --reload
```
(Requires Tesseract installed for OCR outside Docker.)

## Benchmarks (`uv run python -m eval.run_eval`)

Measured locally on CPU (21 curated queries across 12 documents; 8 text images + 2 duplicate chart images, stub LLM at \$0.30 / 1k vision calls):

| Mode | R@1 | R@3 | R@5 | MRR@5 | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `bm25` | 0.952 | 1.000 | 1.000 | 0.976 | 0.27 | 0.51 |
| `dense` | 1.000 | 1.000 | 1.000 | 1.000 | 7.12 | 8.29 |
| `hybrid` | 1.000 | 1.000 | 1.000 | 1.000 | 7.18 | 7.91 |

| OCR Strategy | LLM calls % | Coverage % | Est. \$ / 1k images |
|---|---:|---:|---:|
| `ocr_only` | 0.0% | 80.0% | \$0.000 |
| `llm_only` | 100.0% | 100.0% | \$0.300 |
| `tiered` (Tesseract + SHA-256 cache + fallback) | 10.0% | 100.0% | \$0.030 |

## Design & Architecture
- **Retrieval:** parallel dense (`fastembed` ONNX) + lexical (`bm25s`) fused via RRF (`k=60`), with optional CPU cross-encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`) and paired-bootstrap evaluation (`--rerank`).
- **Security & limits:** 50 MB streamed upload cap (early HTTP 413 abort), magic-byte type detection, explicit CORS allowlist, `x-api-key` auth on FastAPI behind the Next.js BFF (`frontend/`).
- **SSRF safety:** remote `<img>` URLs in HTML are never fetched; only inline data URIs are processed.
- **Cost & concurrency:** OCR/LLM results cached by SHA-256 image hash; LLM fallback calls bounded by a semaphore.
- **Storage:** [ADR 0001 — Local embedded index](docs/decisions/0001-local-index.md).
- **Cloud mapping:** [ADR 0002 — Local Docker to AWS ECS/ALB/OIDC/Bedrock mapping](docs/decisions/0002-production-aws-mapping.md).
- **LLM abstraction:** implement `LLMProvider` (`backend/app/llm/base.py`); Gemini is wired, Bedrock adapter is ready to slot in.

## Status
- [x] Backend: 22 tests passing (fusion, chunking, magic-byte detection, PDF/DOCX/HTML parsing, OCR tiering, API auth/limits/CORS/hybrid query, eval metrics, paired bootstrap & reranking)
- [x] Next.js 16 UI + BFF (`frontend/`): login, upload, search; typechecked, built, and smoke-tested end-to-end against live FastAPI
- [x] CI workflow (`.github/workflows/ci.yml`) + self-contained retrieval/OCR eval harness (`backend/eval/`)
- [ ] Real Gemini call & Docker Compose build not yet run end-to-end; Bedrock adapter & external vector stores (`qdrant`/`pgvector`) are stubs
