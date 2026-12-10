import asyncio
import io

import pytest
from PIL import Image, ImageDraw, ImageFont

from app.config import Settings
from app.ingest.ocr import run_tesseract
from app.ingest.pipeline import Ingestor
from app.llm.base import ImageAnalysis

from .conftest import requires_tesseract

pytestmark = requires_tesseract


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def text_image(text: str) -> bytes:
    img = Image.new("RGB", (900, 160), "white")
    ImageDraw.Draw(img).text((20, 40), text, fill="black", font=ImageFont.load_default(size=48))
    return _png(img)


def chart_like_image() -> bytes:
    """Bars and lines, no text: Tesseract finds nothing useful."""
    img = Image.new("RGB", (400, 300), "white")
    d = ImageDraw.Draw(img)
    for i, h in enumerate((80, 150, 220, 120)):
        d.rectangle((40 + i * 85, 280 - h, 100 + i * 85, 280), fill=(30, 90, 200))
    return _png(img)


class FakeLLM:
    def __init__(self):
        self.calls = 0

    async def analyze_image(self, data, mime_type):
        self.calls += 1
        return ImageAnalysis(caption="Bar chart of quarterly revenue", text="Q1 Q2 Q3 Q4", tags=["chart"])

    async def generate(self, prompt):
        return "stub"


def test_tesseract_reads_clean_text():
    res = run_tesseract(text_image("Hybrid retrieval with BM25"))
    assert "hybrid" in res.text.lower()
    assert res.confidence > 60


def test_clean_text_image_skips_llm():
    llm = FakeLLM()
    ing = Ingestor(Settings(), llm)
    out = asyncio.run(ing.ingest("image", text_image("Reciprocal rank fusion works well"), "a.png"))
    assert llm.calls == 0
    assert out.llm_images == 0
    assert out.chunks and out.chunks[0].source == "ocr"


def test_unreadable_image_falls_back_to_llm_and_caches():
    llm = FakeLLM()
    ing = Ingestor(Settings(), llm)
    data = chart_like_image()
    out = asyncio.run(ing.ingest("image", data, "chart.png"))
    assert llm.calls == 1
    assert out.llm_images == 1
    assert out.chunks[0].source == "llm"
    assert out.chunks[0].meta["tags"] == ["chart"]
    asyncio.run(ing.ingest("image", data, "chart-again.png"))
    assert llm.calls == 1  # served from the image-hash cache


def test_no_llm_keeps_ocr_output():
    ing = Ingestor(Settings(), None)
    out = asyncio.run(ing.ingest("image", chart_like_image(), "chart.png"))
    assert out.llm_images == 0


@pytest.mark.parametrize("fallback", [False])
def test_fallback_can_be_disabled(fallback):
    llm = FakeLLM()
    ing = Ingestor(Settings(llm_fallback_enabled=fallback), llm)
    asyncio.run(ing.ingest("image", chart_like_image(), "chart.png"))
    assert llm.calls == 0
