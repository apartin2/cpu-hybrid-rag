import pytest
from fastapi.testclient import TestClient

from app import main

H = {"x-api-key": "test-key"}

HTML = b"""<!DOCTYPE html><html><body>
<h1>Reciprocal Rank Fusion</h1>
<p>RRF merges rankings from dense vector search and BM25 lexical search without score calibration.</p>
<p>Tesseract performs optical character recognition on scanned pages.</p>
</body></html>"""


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as c:  # runs lifespan: loads the real ONNX embedding model
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_requires_api_key(client):
    assert client.post("/query", json={"query": "x"}).status_code == 401
    assert client.post("/query", json={"query": "x"}, headers={"x-api-key": "bad"}).status_code == 401


def test_ingest_html_then_hybrid_query(client):
    r = client.post("/ingest", headers=H, files={"file": ("rrf.html", HTML, "text/html")})
    assert r.status_code == 200, r.text
    assert r.json()["kind"] == "html" and r.json()["chunks"] >= 1

    r = client.post("/query", headers=H, json={"query": "how does rank fusion combine BM25?", "top_k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["hits"], body
    top = body["hits"][0]
    assert "Reciprocal" in top["text"] or "RRF" in top["text"]
    assert set(top["sources_matched"]) == {"dense", "bm25"}
    assert {"dense", "bm25", "fusion", "total"} <= set(body["latency_ms"])


def test_rejects_unsupported_type(client):
    r = client.post("/ingest", headers=H, files={"file": ("evil.pdf", b"MZ\x90\x00binary", "application/pdf")})
    assert r.status_code == 415


def test_upload_size_limit(client, monkeypatch):
    monkeypatch.setattr(main.settings, "max_upload_bytes", 1024)
    big = b"%PDF-1.4 " + b"x" * 5000
    r = client.post("/ingest", headers=H, files={"file": ("big.pdf", big, "application/pdf")})
    assert r.status_code == 413


def test_cors_allowlist(client):
    ok = client.options("/query", headers={
        "Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "x-api-key"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
    bad = client.options("/query", headers={
        "Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in bad.headers
