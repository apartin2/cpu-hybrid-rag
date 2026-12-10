from app.index.fusion import rrf_fuse
from app.ingest.chunking import chunk_text
from app.ingest.parsers import detect_kind


def test_rrf_prefers_docs_in_both_rankings():
    fused = rrf_fuse({"dense": ["a", "b", "c"], "bm25": ["c", "a", "d"]})
    ids = [x[0] for x in fused]
    assert ids[0] == "a"  # rank 1 + rank 2
    assert set(fused[0][2]) == {"dense", "bm25"}
    assert "d" in ids


def test_chunking_respects_size():
    text = "\n".join(f"paragraph {i} " + "x" * 100 for i in range(50))
    chunks = chunk_text(text, size=500, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 700 for c in chunks)


def test_detect_kind():
    assert detect_kind(b"%PDF-1.7 ...", "a.bin") == "pdf"
    assert detect_kind(b"\x89PNG\r\n\x1a\n", "a.txt") == "image"
    assert detect_kind(b"<!DOCTYPE html><html></html>", "a.html") == "html"
    assert detect_kind(b"MZ\x90\x00", "evil.pdf") is None
