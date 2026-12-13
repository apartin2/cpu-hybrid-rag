"""Format detection (magic bytes, not trusting extensions) and parsing into text blocks + images."""

import io
import re
from dataclasses import dataclass, field


@dataclass
class ImageRef:
    data: bytes
    mime: str
    page: int | None = None


@dataclass
class ParsedDoc:
    # (page, text) pairs; page is None for formats without pages
    texts: list[tuple[int | None, str]] = field(default_factory=list)
    images: list[ImageRef] = field(default_factory=list)


def detect_kind(data: bytes, filename: str) -> str | None:
    head = data[:16]
    name = filename.lower()
    if head.startswith(b"%PDF"):
        return "pdf"
    if head.startswith(b"PK\x03\x04") and name.endswith(".docx"):
        return "docx"
    if head.startswith(b"\x89PNG") or head[:3] == b"\xff\xd8\xff":
        return "image"
    if head[:4] in (b"II*\x00", b"MM\x00*") or (head[:4] == b"RIFF" and data[8:12] == b"WEBP"):
        return "image"
    if re.match(rb"\s*(<!doctype html|<html|<head|<body|<\?xml)", data[:512], re.IGNORECASE):
        return "html"
    if name.endswith((".html", ".htm")) and b"<" in data[:2048]:
        return "html"
    return None


def _mime(data: bytes) -> str:
    if data.startswith(b"\x89PNG"):
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "image/tiff"
    if data[:4] == b"RIFF":
        return "image/webp"
    return "application/octet-stream"


def parse_pdf(data: bytes, min_text_chars: int = 20, layout_mode: str = "text") -> ParsedDoc:
    import pymupdf as fitz  # PyMuPDF

    if layout_mode not in ("text", "markdown"):
        raise ValueError(f"unsupported pdf_layout_mode: {layout_mode!r}")

    doc = ParsedDoc()
    md_by_page: dict[int, str] = {}
    with fitz.open(stream=data, filetype="pdf") as pdf:
        if layout_mode == "markdown":
            import pymupdf4llm

            for page_obj in pymupdf4llm.to_markdown(pdf, page_chunks=True):
                pno = int(page_obj["metadata"]["page_number"])
                md_by_page[pno] = page_obj["text"].strip()

        for i, page in enumerate(pdf, start=1):
            text = md_by_page.get(i, "") if layout_mode == "markdown" else page.get_text("text").strip()
            if text:
                doc.texts.append((i, text))
            for img in page.get_images(full=True):
                extracted = pdf.extract_image(img[0])
                if extracted and len(extracted["image"]) > 2048:  # skip tiny icons/bullets
                    doc.images.append(
                        ImageRef(extracted["image"], f"image/{extracted['ext']}", page=i)
                    )
            if len(page.get_text("text").strip()) < min_text_chars:  # scanned page: rasterize whole page for OCR
                png = page.get_pixmap(dpi=200).tobytes("png")
                doc.images.append(ImageRef(png, "image/png", page=i))
    return doc


def parse_docx(data: bytes) -> ParsedDoc:
    import docx

    d = docx.Document(io.BytesIO(data))
    out = ParsedDoc()
    text = "\n".join(p.text for p in d.paragraphs if p.text.strip())
    for table in d.tables:
        for row in table.rows:
            text += "\n" + " | ".join(c.text.strip() for c in row.cells)
    if text.strip():
        out.texts.append((None, text))
    for rel in d.part.rels.values():
        if "image" in rel.reltype:
            blob = rel.target_part.blob
            out.images.append(ImageRef(blob, _mime(blob)))
    return out


def parse_html(data: bytes) -> ParsedDoc:
    import base64

    from selectolax.lexbor import LexborHTMLParser

    tree = LexborHTMLParser(data.decode("utf-8", errors="replace"))
    out = ParsedDoc()
    # Only inline data: URIs are processed; remote <img src> are NOT fetched (SSRF safety).
    for node in tree.css("img"):
        src = node.attributes.get("src") or ""
        if src.startswith("data:image/") and ";base64," in src:
            blob = base64.b64decode(src.split(";base64,", 1)[1], validate=False)
            out.images.append(ImageRef(blob, _mime(blob)))
        elif node.attributes.get("alt"):
            out.texts.append((None, f"[image alt: {node.attributes['alt']}]"))
    tree.strip_tags(["script", "style", "noscript", "svg"])
    body = tree.body.text(separator="\n", strip=True) if tree.body else ""
    if body:
        out.texts.append((None, body))
    return out


def parse_image(data: bytes) -> ParsedDoc:
    return ParsedDoc(images=[ImageRef(data, _mime(data))])


def parse(kind: str, data: bytes, layout_mode: str = "text") -> ParsedDoc:
    if kind == "pdf":
        return parse_pdf(data, layout_mode=layout_mode)
    return {
        "docx": parse_docx,
        "html": parse_html,
        "image": parse_image,
    }[kind](data)
