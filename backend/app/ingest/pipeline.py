"""Ingestion: parse -> tiered OCR (Tesseract, LLM fallback) -> chunk -> metadata."""

import asyncio
import hashlib
import uuid
from dataclasses import dataclass

from ..config import Settings
from ..llm import LLMProvider
from .chunking import chunk_markdown, chunk_text
from .ocr import run_tesseract
from .parsers import ImageRef, parse


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    filename: str
    page: int | None
    text: str
    source: str  # text | ocr | llm
    meta: dict


@dataclass
class IngestResult:
    doc_id: str
    chunks: list[Chunk]
    ocr_images: int = 0
    llm_images: int = 0


class Ingestor:
    def __init__(self, settings: Settings, llm: LLMProvider | None) -> None:
        self.s = settings
        self.llm = llm
        self._cache: dict[str, tuple[str, str, dict]] = {}  # sha256 -> (text, source, meta)
        self._sem = asyncio.Semaphore(4)  # bound concurrent LLM calls

    async def _process_image(self, img: ImageRef) -> tuple[str, str, dict]:
        key = hashlib.sha256(img.data).hexdigest()
        if key in self._cache:
            return self._cache[key]

        ocr = await asyncio.to_thread(run_tesseract, img.data)
        good = ocr.confidence >= self.s.ocr_min_confidence and len(ocr.text) >= self.s.ocr_min_chars
        result: tuple[str, str, dict] = (ocr.text, "ocr", {"ocr_confidence": round(ocr.confidence, 1)})

        if not good and self.llm and self.s.llm_fallback_enabled:
            async with self._sem:
                try:
                    a = await self.llm.analyze_image(img.data, img.mime)
                    text = "\n".join(x for x in (a.caption, a.text) if x)
                    result = (
                        text or ocr.text,
                        "llm",
                        {"tags": a.tags, "ocr_confidence": round(ocr.confidence, 1)},
                    )
                except Exception as e:  # noqa: BLE001 - keep OCR output if the provider fails
                    result[2]["llm_error"] = type(e).__name__
        self._cache[key] = result
        return result

    async def ingest(self, kind: str, data: bytes, filename: str) -> IngestResult:
        doc_id = uuid.uuid4().hex[:12]
        layout = self.s.pdf_layout_mode if kind == "pdf" else "text"
        parsed = await asyncio.to_thread(parse, kind, data, layout)
        chunks: list[Chunk] = []
        chunker = chunk_markdown if (kind == "pdf" and layout == "markdown") else chunk_text

        def add(text: str, page: int | None, source: str, meta: dict) -> None:
            for piece in chunker(text, self.s.chunk_chars, self.s.chunk_overlap):
                chunks.append(
                    Chunk(f"{doc_id}-{len(chunks)}", doc_id, filename, page, piece, source, meta)
                )

        for page, text in parsed.texts:
            add(text, page, "text", {})

        processed = await asyncio.gather(*(self._process_image(i) for i in parsed.images))
        llm_count = 0
        for img, (text, source, meta) in zip(parsed.images, processed, strict=True):
            llm_count += source == "llm"
            if text.strip():
                add(text, img.page, source, meta)

        return IngestResult(doc_id, chunks, len(parsed.images), llm_count)
