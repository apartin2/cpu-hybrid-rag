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
cp .env.example .env.local
cp frontend/.env.example frontend/.env.local   # set SESSION_SECRET (32+ chars), APP_PASSWORD, BACKEND_API_KEY (= API_KEY)
docker compose up --build                      # backend on :8000, Next.js BFF on :3000 (override via BACKEND_PORT / FRONTEND_PORT)
```

Local backend dev:
```bash
cd backend
uv python install 3.12 && uv sync
uv run ruff check app tests eval
uv run pytest -q
uv run python -m eval.run_eval
uv run python ../scripts/fetch_samples.py && uv run python -m eval.run_pdf_eval --rerank
# Optional layout-aware Markdown + heading-breadcrumb ablation:
uv run python -m eval.run_pdf_eval --layout markdown
uv run uvicorn app.main:app --reload
```
(Requires Tesseract installed for OCR outside Docker.)

## Benchmarks

### 1. Real-PDF Page-Level Ablation (`uv run python -m eval.run_pdf_eval --rerank`)
Measured locally on CPU across **173 real chunks** from `attention-is-all-you-need.pdf` + `nist-ai-rmf-1.0.pdf` (20 page-level queries; downloaded via `python scripts/fetch_samples.py`):

| Tier / Mode | R@1 | R@3 | R@5 | MRR@5 | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `bm25` (lexical) | 0.800 | 0.950 | 1.000 | 0.887 | 0.29 | 0.94 |
| `dense` (ONNX `bge-small`) | 0.600 | 0.800 | 0.900 | 0.698 | 8.72 | 12.04 |
| `hybrid` (RRF `k=60`) | 0.800 | 0.950 | 1.000 | 0.887 | 13.08 | 20.20 |
| `nb_fusion` (5-fold CV Gaussian NB) | 0.800 | 1.000 | 1.000 | 0.892 | 0.06 | 0.14 |
| `hybrid+rerank` (ONNX cross-encoder) | 0.950 | 0.950 | 1.000 | 0.960 | 1227.38 | 1510.33 |

* `nb_fusion` timing measures scoring/ranking latency over precomputed `(bm25_norm, dense_sim, exact_overlap, len_k)` features.
* Paired bootstrap MRR@5 (`hybrid+rerank - hybrid`): `+0.0725`, 95% CI `[-0.0025, +0.1700]`, `p=0.0740`.

### 2. Fast CI Smoke & OCR Call-Reduction Check (`uv run python -m eval.run_eval --rerank`)
The 12-doc synthetic corpus is a fast CI regression check (non-overlapping topics saturate at `1.000` MRR for `dense`/`hybrid`). The OCR table below runs on a **synthetic fixture** (8 readable text images + 2 duplicate chart images, stub LLM at an illustrative \$0.30 / 1k vision calls) to verify call-reduction mechanics rather than claim production spend savings:

| OCR Strategy | LLM calls % | Coverage % | Est. \$ / 1k images |
|---|---:|---:|---:|
| `ocr_only` | 0.0% | 80.0% | \$0.000 |
| `llm_only` | 100.0% | 100.0% | \$0.300 |
| `tiered` (Tesseract + SHA-256 cache + fallback) | 10.0% | 100.0% | \$0.030 |

### Free vs. Paid Architecture Ladder (Takeaways)

1. **Never trust dense-only on technical/structured docs:** With 173 overlapping chunks, `dense` alone drops to `0.600` R@1 (`0.698` MRR@5), while `bm25` hits `0.800` R@1 in `0.29 ms` because table numbers and section labels matter.
2. **Tiny-train classical ML (`nb_fusion`) is nearly free:** 5-fold CV Gaussian Naive Bayes over 4 pairwise features nudges R@3 to `1.000` (`0.892` MRR@5) with `<0.1 ms` scoring and zero neural rerank cost.
3. **Cross-encoder reranking (`hybrid+rerank`) earns its keep on quality—at a 94x CPU latency tax:** It lifts R@1 from `0.800` to `0.950` (`0.960` MRR@5), but costs `~1.2 s` per query on CPU. Keep it opt-in (`rerank=true`) rather than always-on.
4. **Paid API tier (Vision LLM / synthesis):** Reserve paid tokens for the hard tail local tools miss—here, unreadable charts/diagrams (`10%` of images, cutting vision spend by 90% vs. `llm_only` while keeping `100%` coverage).

## Design & Architecture
- **Retrieval:** parallel dense (`fastembed` ONNX) + lexical (`bm25s`) fused via RRF (`k=60`), with optional CPU cross-encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`) and paired-bootstrap evaluation (`--rerank`).
- **Security & limits:** 50 MB streamed upload cap (early HTTP 413 abort), magic-byte type detection, explicit CORS allowlist, `x-api-key` auth on FastAPI behind the Next.js BFF (`frontend/`).
- **SSRF safety:** remote `<img>` URLs in HTML are never fetched; only inline data URIs are processed.
- **Cost & concurrency:** OCR/LLM results cached by SHA-256 image hash; LLM fallback calls bounded by a semaphore.
- **Storage:** [ADR 0001 — Local embedded index](docs/decisions/0001-local-index.md).
- **Cloud mapping:** [ADR 0002 — Local Docker to AWS ECS/ALB/OIDC/Bedrock mapping](docs/decisions/0002-production-aws-mapping.md).
- **LLM abstraction:** implement `LLMProvider` (`backend/app/llm/base.py`); Gemini is wired, Bedrock adapter is ready to slot in.

## Status
- [x] Backend: 23 tests passing (fusion, chunking, magic-byte detection, PDF/DOCX/HTML parsing, OCR tiering, API auth/limits/CORS/hybrid query, eval metrics, paired bootstrap, Naive Bayes fusion & reranking)
- [x] Next.js 16 UI + BFF (`frontend/`): login, upload, search; typechecked, built, and smoke-tested end-to-end against live FastAPI
- [x] CI workflow (`.github/workflows/ci.yml`) + self-contained retrieval/OCR eval harness (`backend/eval/`)
- [x] Docker Compose build & runtime verified end-to-end (Alpine Next.js BFF + Debian FastAPI/Tesseract/ONNX + `/data` volume persistence across container restarts)
- [ ] Live Gemini vision fallback call (requires `GEMINI_API_KEY`); Bedrock adapter & external vector stores (`qdrant`/`pgvector`) are stubs
