"""Pure-NumPy Gaussian Naive Bayes feature-fusion ranker (zero extra dependencies)."""

import re

import numpy as np

_STOP = {"the", "a", "an", "is", "are", "how", "what", "when", "why", "do", "does", "in", "on", "of", "to", "for", "and", "or"}


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9_-]+", text.lower()) if t not in _STOP and len(t) > 1}


def pair_features(query: str, doc_text: str, bm25_norm: float, dense_sim: float) -> list[float]:
    q_toks = _tokens(query)
    d_toks = _tokens(doc_text)
    overlap = len(q_toks & d_toks) / max(len(q_toks), 1)
    return [bm25_norm, dense_sim, overlap, len(doc_text) / 1000.0]


class GaussianNB:
    """Minimal 2-class Gaussian Naive Bayes in NumPy for retrieval feature fusion."""

    def __init__(self, var_smoothing: float = 1e-4) -> None:
        self.var_smoothing = var_smoothing
        self.classes = np.array([0, 1])
        self.log_priors = np.zeros(2)
        self.means = np.zeros((2, 1))
        self.vars = np.ones((2, 1))

    def fit(self, x: np.ndarray, y: np.ndarray) -> "GaussianNB":
        eps = self.var_smoothing * float(np.var(x, axis=0).max() or 1.0)
        self.means = np.zeros((2, x.shape[1]), dtype=np.float64)
        self.vars = np.ones((2, x.shape[1]), dtype=np.float64)
        for idx, cls in enumerate((0, 1)):
            sub = x[y == cls]
            self.log_priors[idx] = np.log(max(len(sub), 1) / len(y))
            self.means[idx] = sub.mean(axis=0)
            self.vars[idx] = sub.var(axis=0) + eps
        return self

    def predict_log_odds(self, x: np.ndarray) -> np.ndarray:
        """Return log P(y=1|x) - log P(y=0|x) for ranking."""
        ll = []
        for idx in (0, 1):
            var = self.vars[idx]
            diff = x - self.means[idx]
            log_lik = -0.5 * np.sum(np.log(2.0 * np.pi * var) + (diff * diff) / var, axis=1)
            ll.append(self.log_priors[idx] + log_lik)
        return ll[1] - ll[0]
