"""Local embedded hybrid store: NumPy cosine (dense) + bm25s (lexical), persisted to DATA_DIR.

Dense and BM25 searches run in parallel threads; results fused with RRF. Brute-force cosine is
fine up to ~100k chunks on CPU; swap in FAISS/hnswlib behind the same interface if you need more.
BM25 is rebuilt on add (cheap at this scale); vectors are appended.
"""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..config import Settings
from ..ingest.pipeline import Chunk
from .fusion import rrf_fuse


class Embedder:
    def __init__(self, model: str) -> None:
        from fastembed import TextEmbedding

        self._m = TextEmbedding(model)

    def embed(self, texts: list[str]) -> np.ndarray:
        v = np.array(list(self._m.embed(texts)), dtype=np.float32)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


class Reranker:
    """Lazy-loaded CPU ONNX cross-encoder reranker."""

    def __init__(self, model: str) -> None:
        self._model_name = model
        self._m = None

    def score(self, query: str, docs: list[str]) -> list[float]:
        if self._m is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._m = TextCrossEncoder(self._model_name)
        return [float(s) for s in self._m.rerank(query, docs)]


class LocalHybridStore:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.s = settings
        self.dir = Path(settings.data_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or Embedder(settings.embedding_model)
        self.reranker = reranker or Reranker(settings.rerank_model)
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=2)
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, 0), dtype=np.float32)
        self._bm25 = None
        self._load()

    # --- persistence -------------------------------------------------------------------
    def _load(self) -> None:
        cp, vp = self.dir / "chunks.jsonl", self.dir / "vectors.npy"
        if cp.exists() and vp.exists():
            self.chunks = [Chunk(**json.loads(line)) for line in cp.read_text("utf-8").splitlines()]
            self.vectors = np.load(vp)
            self._rebuild_bm25()

    def _save(self) -> None:
        (self.dir / "chunks.jsonl").write_text(
            "\n".join(json.dumps(asdict(c)) for c in self.chunks), encoding="utf-8"
        )
        np.save(self.dir / "vectors.npy", self.vectors)

    def _rebuild_bm25(self) -> None:
        import bm25s

        if not self.chunks:
            self._bm25 = None
            return
        r = bm25s.BM25()
        r.index(bm25s.tokenize([c.text for c in self.chunks], stopwords="en", show_progress=False),
                show_progress=False)
        self._bm25 = r

    # --- API ---------------------------------------------------------------------------
    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vecs = self.embedder.embed([c.text for c in chunks])
        with self._lock:
            self.vectors = vecs if self.vectors.size == 0 else np.vstack([self.vectors, vecs])
            self.chunks.extend(chunks)
            self._rebuild_bm25()
            self._save()

    def count(self) -> int:
        return len(self.chunks)

    def _dense(self, query: str, k: int) -> list[str]:
        q = self.embedder.embed([query])[0]
        sims = self.vectors @ q
        idx = np.argsort(-sims)[:k]
        return [self.chunks[i].chunk_id for i in idx]

    def _bm25_search(self, query: str, k: int) -> list[str]:
        import bm25s

        if self._bm25 is None:
            return []
        toks = bm25s.tokenize([query], stopwords="en", show_progress=False)
        if not toks.vocab:
            return []
        k = min(k, len(self.chunks))
        idx, scores = self._bm25.retrieve(toks, k=k, show_progress=False)
        return [self.chunks[i].chunk_id for i, sc in zip(idx[0], scores[0], strict=True) if sc > 0]

    def search(self, query: str, top_k: int, mode: str = "hybrid", rerank: bool = False):
        if mode not in ("hybrid", "dense", "bm25"):
            raise ValueError(f"unsupported search mode: {mode!r}")
        if not self.chunks:
            return [], {"dense": 0.0, "bm25": 0.0, "fusion": 0.0}
        pool_k = max(top_k * 4, 20)
        timings: dict[str, float] = {}

        def timed(name, fn):
            t = time.perf_counter()
            out = fn(query, pool_k)
            timings[name] = (time.perf_counter() - t) * 1000
            return out

        with self._lock:
            rankings: dict[str, list[str]] = {}
            if mode == "hybrid":
                fd = self._pool.submit(timed, "dense", self._dense)
                fb = self._pool.submit(timed, "bm25", self._bm25_search)
                rankings = {"dense": fd.result(), "bm25": fb.result()}
            elif mode == "dense":
                rankings = {"dense": timed("dense", self._dense)}
            else:
                rankings = {"bm25": timed("bm25", self._bm25_search)}

            t = time.perf_counter()
            cand_k = pool_k if rerank else top_k
            fused = rrf_fuse(rankings, self.s.rrf_k)[:cand_k]
            timings["fusion"] = (time.perf_counter() - t) * 1000
            by_id = {c.chunk_id: c for c in self.chunks}
            results = [(by_id[cid], score, m) for cid, score, m in fused]

        if rerank and results:
            t = time.perf_counter()
            scores = self.reranker.score(query, [c.text for c, _, _ in results])
            results = sorted(
                ((c, s, m) for (c, _, m), s in zip(results, scores, strict=True)),
                key=lambda x: -x[1],
            )[:top_k]
            timings["rerank"] = (time.perf_counter() - t) * 1000
        return results, timings
