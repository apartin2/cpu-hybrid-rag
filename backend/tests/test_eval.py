import tempfile

import numpy as np

from app.config import Settings
from app.index.local import LocalHybridStore
from app.ingest.pipeline import Chunk
from eval.nb_fusion import GaussianNB, pair_features
from eval.run_eval import compute_metrics, paired_bootstrap


def test_compute_metrics():
    m = compute_metrics(
        "hybrid",
        rankings=[["a", "b"], ["x", "a"], ["z", "y", "c"]],
        expected=["a", "a", "c"],
        latencies=[2.0, 4.0, 6.0],
    )
    assert m.recall_at_1 == round(1 / 3, 3)
    assert m.recall_at_3 == 1.0
    assert m.mrr_at_5 == round((1.0 + 0.5 + 1 / 3) / 3, 3)
    assert m.p50_ms == 4.0


def test_paired_bootstrap():
    b = paired_bootstrap([0.5, 0.5, 0.5, 0.5], [1.0, 1.0, 1.0, 1.0], n_resamples=200)
    assert b["delta"] == 0.5
    assert b["ci_low"] == 0.5 and b["ci_high"] == 0.5
    assert b["p_value"] == 0.0


class _FakeEmbedder:
    def embed(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 4), dtype=np.float32) * 0.5


class _FakeReranker:
    def score(self, query: str, docs: list[str]) -> list[float]:
        return [1.0 if "target" in d else 0.1 for d in docs]


def test_rerank_reorders_hits():
    with tempfile.TemporaryDirectory() as tmp:
        store = LocalHybridStore(Settings(data_dir=tmp), embedder=_FakeEmbedder(), reranker=_FakeReranker())
        store.add([
            Chunk("c1", "d1", "a.txt", None, "first plain chunk", "text", {}),
            Chunk("c2", "d2", "b.txt", None, "second target chunk", "text", {}),
        ])
        hits, timings = store.search("chunk", top_k=2, rerank=True)
        assert hits[0][0].chunk_id == "c2"
        assert "rerank" in timings


def test_gaussian_nb_ranks_positive_higher():
    x = np.array([
        pair_features("hybrid rrf", "hybrid rrf fusion", 0.9, 0.8),
        pair_features("hybrid rrf", "unrelated weather text", 0.1, 0.1),
        pair_features("bm25 dense", "bm25 dense search", 0.85, 0.75),
        pair_features("bm25 dense", "random noise", 0.05, 0.15),
    ])
    y = np.array([1, 0, 1, 0])
    nb = GaussianNB().fit(x, y)
    scores = nb.predict_log_odds(x)
    assert scores[0] > scores[1] and scores[2] > scores[3]
