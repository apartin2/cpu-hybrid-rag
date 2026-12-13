import asyncio
import io

import docx
import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFont

from app.config import Settings
from app.ingest.chunking import chunk_markdown
from app.ingest.parsers import detect_kind, parse_docx, parse_pdf
from app.ingest.pipeline import Ingestor

from .conftest import requires_tesseract


def _png(text: str | None = None) -> bytes:
    img = Image.new("RGB", (900, 160), "white")
    if text:
        ImageDraw.Draw(img).text((20, 40), text, fill="black", font=ImageFont.load_default(size=48))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def make_pdf(text_page: str, scanned_text: str | None = None) -> bytes:
    pdf = fitz.open()
    p1 = pdf.new_page()
    p1.insert_text((72, 72), text_page, fontsize=12)
    if scanned_text:  # page 2 has no text layer: image only, like a scan
        p2 = pdf.new_page()
        p2.insert_image(fitz.Rect(50, 50, 550, 150), stream=_png(scanned_text))
    out = pdf.tobytes()
    pdf.close()
    return out


def make_docx(with_image: bool = True) -> bytes:
    d = docx.Document()
    d.add_paragraph("Quarterly report on hybrid retrieval latency.")
    t = d.add_table(rows=1, cols=2)
    t.rows[0].cells[0].text = "metric"
    t.rows[0].cells[1].text = "p95 latency"
    if with_image:
        d.add_picture(io.BytesIO(_png("Embedded figure caption")))
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def test_pdf_text_layer():
    data = make_pdf("Dense retrieval and BM25 complement each other.")
    assert detect_kind(data, "x.pdf") == "pdf"
    parsed = parse_pdf(data)
    assert parsed.texts and parsed.texts[0][0] == 1
    assert "BM25" in parsed.texts[0][1]
    assert parsed.images == []


def test_pdf_scanned_page_is_rasterized_for_ocr():
    parsed = parse_pdf(make_pdf("Text page one is long enough.", scanned_text="Scanned page two"))
    pages_with_images = {i.page for i in parsed.images}
    assert 2 in pages_with_images
    assert 1 not in {p for p, _ in parsed.texts if p == 2}


def test_docx_text_table_and_image():
    data = make_docx()
    assert detect_kind(data, "r.docx") == "docx"
    assert detect_kind(data, "r.zip") is None  # zip without .docx name is not trusted
    parsed = parse_docx(data)
    text = parsed.texts[0][1]
    assert "hybrid retrieval" in text and "p95 latency" in text
    assert len(parsed.images) == 1


@requires_tesseract
def test_pdf_end_to_end_ocr_chunks_carry_page_and_source():
    data = make_pdf("Plain text layer about reranking.", scanned_text="Scanned reciprocal fusion")
    out = asyncio.run(Ingestor(Settings(), None).ingest("pdf", data, "mixed.pdf"))
    by_source = {c.source for c in out.chunks}
    assert {"text", "ocr"} <= by_source
    ocr_chunk = next(c for c in out.chunks if c.source == "ocr")
    assert ocr_chunk.page == 2 and "fusion" in ocr_chunk.text.lower()


@requires_tesseract
def test_docx_embedded_image_is_ocrd():
    out = asyncio.run(Ingestor(Settings(), None).ingest("docx", make_docx(), "r.docx"))
    assert any(c.source == "ocr" and "caption" in c.text.lower() for c in out.chunks)


def test_chunk_markdown_preserves_heading_breadcrumbs():
    md = "# Section 1\n## Table 3\nFirst detail.\n\n" + ("word " * 120)
    chunks = chunk_markdown(md, size=250, overlap=20)
    assert len(chunks) >= 2
    assert all(c.startswith("[Section 1 > Table 3]\n") for c in chunks)


def test_pdf_markdown_layout_mode():
    data = make_pdf("Dense retrieval and BM25 complement each other.")
    parsed = parse_pdf(data, layout_mode="markdown")
    assert parsed.texts and "BM25" in parsed.texts[0][1]
