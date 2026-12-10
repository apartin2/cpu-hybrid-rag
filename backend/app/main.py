import time
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .auth import require_api_key
from .config import get_settings
from .index import build_store
from .ingest.parsers import detect_kind
from .ingest.pipeline import Ingestor
from .llm import build_llm
from .schemas import Hit, IngestResponse, QueryRequest, QueryResponse

settings = get_settings()
state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    llm = build_llm(settings)
    state["llm"] = llm
    state["ingestor"] = Ingestor(settings, llm)
    state["store"] = build_store(settings)
    yield


app = FastAPI(title="cpu-hybrid-rag", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_list,  # explicit allowlist; never "*" with credentials
    allow_methods=["GET", "POST"],
    allow_headers=["x-api-key", "content-type"],
    max_age=600,
)


@app.get("/health")
def health():
    store = state.get("store")
    return {"status": "ok", "chunks": store.count() if store else 0,
            "llm": state.get("llm") is not None}


async def read_limited(file: UploadFile, limit: int) -> bytes:
    """Stream the upload and abort as soon as it exceeds the limit."""
    buf = bytearray()
    while chunk := await file.read(1024 * 1024):
        buf.extend(chunk)
        if len(buf) > limit:
            raise HTTPException(413, f"file exceeds {limit // (1024 * 1024)} MB limit")
    return bytes(buf)


@app.post("/ingest", response_model=IngestResponse, dependencies=[Depends(require_api_key)])
async def ingest(request: Request, file: Annotated[UploadFile, File(...)]):
    declared = request.headers.get("content-length")
    # multipart overhead is small; reject obviously oversized requests before reading the body
    if declared and declared.isdigit() and int(declared) > settings.max_upload_bytes + 1024 * 64:
        raise HTTPException(413, "request too large")
    data = await read_limited(file, settings.max_upload_bytes)
    filename = file.filename or "upload"
    kind = detect_kind(data, filename)
    if kind is None:
        raise HTTPException(415, "unsupported file type (pdf, docx, html, png/jpg/tiff/webp)")
    result = await state["ingestor"].ingest(kind, data, filename)
    state["store"].add(result.chunks)
    return IngestResponse(
        doc_id=result.doc_id, filename=filename, kind=kind, chunks=len(result.chunks),
        ocr_images=result.ocr_images, llm_fallback_images=result.llm_images,
    )


@app.post("/query", response_model=QueryResponse, dependencies=[Depends(require_api_key)])
async def query(req: QueryRequest):
    t0 = time.perf_counter()
    hits, timings = state["store"].search(req.query, req.top_k, mode=req.mode, rerank=req.rerank)
    out = [
        Hit(chunk_id=c.chunk_id, doc_id=c.doc_id, filename=c.filename, page=c.page, text=c.text,
            score=score, source=c.source, sources_matched=matched)
        for c, score, matched in hits
    ]
    answer = None
    if req.answer and state["llm"] and out:
        ctx = "\n\n".join(f"[{i + 1}] {h.text}" for i, h in enumerate(out))
        t1 = time.perf_counter()
        answer = await state["llm"].generate(
            "Answer using only the context. Cite sources like [1]. If unknown, say so.\n\n"
            f"Context:\n{ctx}\n\nQuestion: {req.query}"
        )
        timings["llm"] = (time.perf_counter() - t1) * 1000
    timings["total"] = (time.perf_counter() - t0) * 1000
    return QueryResponse(hits=out, answer=answer, latency_ms={k: round(v, 2) for k, v in timings.items()})
