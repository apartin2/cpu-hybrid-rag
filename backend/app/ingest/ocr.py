import io
from dataclasses import dataclass


@dataclass
class OcrResult:
    text: str
    confidence: float  # mean word confidence, 0-100


def run_tesseract(data: bytes) -> OcrResult:
    import pytesseract
    from PIL import Image

    from ..config import get_settings

    if get_settings().tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = get_settings().tesseract_cmd
    img = Image.open(io.BytesIO(data)).convert("L")
    d = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
    words, confs = [], []
    for w, c in zip(d["text"], d["conf"], strict=True):
        if w.strip() and float(c) >= 0:
            words.append(w)
            confs.append(float(c))
    mean = sum(confs) / len(confs) if confs else 0.0
    return OcrResult(" ".join(words), mean)
