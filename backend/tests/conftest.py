import os
import shutil
import tempfile

# Must run before `app` is imported (settings are read at import time).
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="rag-test-")
os.environ["API_KEY"] = "test-key"
os.environ["LLM_PROVIDER"] = "none"  # tests never call a real LLM
os.environ["CORS_ORIGINS"] = "http://localhost:3000"

import pytest  # noqa: E402


def tesseract_available() -> bool:
    return bool(shutil.which("tesseract") or os.environ.get("TESSERACT_CMD"))


requires_tesseract = pytest.mark.skipif(
    not tesseract_available(), reason="tesseract not installed (set TESSERACT_CMD or add to PATH)"
)
