"""Real-PDF page-level retrieval benchmark on data/samples/*.pdf (173+ chunks, hard distractors)."""

import argparse
import asyncio
import tempfile
import time
from pathlib import Path

import numpy as np

from app.config import Settings
from app.index.local import LocalHybridStore
from app.ingest.ocr import run_tesseract
from app.ingest.parsers import parse_pdf
from app.ingest.pipeline import Ingestor

from .nb_fusion import GaussianNB, pair_features
from .run_eval import RetrievalMetrics, compute_metrics, paired_bootstrap

# Grounded (query, target = "filename:page") pairs across Attention Is All You Need & NIST AI RMF 1.0.
PDF_QUERIES: list[dict[str, str]] = [
    {"query": "Why does Scaled Dot-Product Attention divide by sqrt(d_k)?", "expected": "attention-is-all-you-need.pdf:4"},
    {"query": "What are the encoder and decoder stack sizes N=6 in Figure 1?", "expected": "attention-is-all-you-need.pdf:3"},
    {"query": "How does Multi-Head Attention project queries keys and values into h subspaces?", "expected": "attention-is-all-you-need.pdf:5"},
    {"query": "Table 1 maximum path length and per-layer complexity O(n^2 d) vs recurrent O(n d^2)", "expected": "attention-is-all-you-need.pdf:6"},
    {"query": "Why use byte-pair encoding and word-piece representations for machine translation?", "expected": "attention-is-all-you-need.pdf:7"},
    {"query": "Table 2 BLEU scores on WMT 2014 English-to-German and English-to-French newstest2014", "expected": "attention-is-all-you-need.pdf:8"},
    {"query": "Table 3 ablation variations on Transformer base model perplexity newstest2013", "expected": "attention-is-all-you-need.pdf:9"},
    {"query": "Table 4 English constituency parsing Section 23 WSJ F1 score", "expected": "attention-is-all-you-need.pdf:10"},
    {"query": "What optimizer beta1 beta2 epsilon and warmup steps were used to train Transformer?", "expected": "attention-is-all-you-need.pdf:7"},
    {"query": "What is label smoothing epsilon_ls used during training?", "expected": "attention-is-all-you-need.pdf:8"},
    {"query": "Fig 1 examples of potential harms to people organizations and ecosystems", "expected": "nist-ai-rmf-1.0.pdf:10"},
    {"query": "Why do organizations need accountability mechanisms roles and incentive structures for AI risk?", "expected": "nist-ai-rmf-1.0.pdf:14"},
    {"query": "How should organizations handle tradeoffs between fairness and other trustworthiness values?", "expected": "nist-ai-rmf-1.0.pdf:18"},
    {"query": "Four Principles of Explainable Artificial Intelligence and interpretability risks", "expected": "nist-ai-rmf-1.0.pdf:22"},
    {"query": "What is the NIST AI RMF Playbook online companion resource?", "expected": "nist-ai-rmf-1.0.pdf:26"},
    {"query": "How does system complexity introduce uncertainty into AI risk management?", "expected": "nist-ai-rmf-1.0.pdf:30"},
    {"query": "Table 3 categories and subcategories for the MEASURE function MEASURE 1", "expected": "nist-ai-rmf-1.0.pdf:34"},
    {"query": "Table 4 categories and subcategories for MANAGE 4 risk treatments and recovery", "expected": "nist-ai-rmf-1.0.pdf:38"},
    {"query": "Role of senior leadership and Board of Directors in AI governance", "expected": "nist-ai-rmf-1.0.pdf:42"},
    {"query": "What are the four core functions Govern Map Measure and Manage?", "expected": "nist-ai-rmf-1.0.pdf:26"},
]


def _chunk_target(filename: str, page: int | None) -> str:
    return f"{filename}:{page}"


def _run_nb_cv_pdf(store: LocalHybridStore) -> RetrievalMetrics:
    import bm25s

    n_chunks = len(store.chunks)
    targets = [_chunk_target(c.filename, c.page) for c in store.chunks]
    texts = [c.text for c in store.chunks]

    per_q_feats: list[np.ndarray] = []
    per_q_labels: list[np.ndarray] = []
    for q in PDF_QUERIES:
        q_text = q["query"]
        q_vec = store.embedder.embed([q_text])[0]
        dense_sims = store.vectors @ q_vec

        bm25_scores = np.zeros(n_chunks, dtype=np.float64)
        if store._bm25 is not None:
            toks = bm25s.tokenize([q_text], stopwords="en", show_progress=False)
            if toks.vocab:
                idx, sc = store._bm25.retrieve(toks, k=n_chunks, show_progress=False)
                for i, s in zip(idx[0], sc[0], strict=True):
                    bm25_scores[int(i)] = float(s)
        max_b = float(bm25_scores.max()) or 1.0
        bm25_norm = bm25_scores / max_b

        feats = np.array(
            [pair_features(q_text, texts[i], float(bm25_norm[i]), float(dense_sims[i])) for i in range(n_chunks)],
            dtype=np.float64,
        )
        labels = np.array([1 if targets[i] == q["expected"] else 0 for i in range(n_chunks)], dtype=np.int64)
        per_q_feats.append(feats)
        per_q_labels.append(labels)

    rankings: list[list[str]] = [[] for _ in PDF_QUERIES]
    latencies: list[float] = [0.0 for _ in PDF_QUERIES]
    n_folds = 5
    for fold in range(n_folds):
        train_idx = [i for i in range(len(PDF_QUERIES)) if i % n_folds != fold]
        test_idx = [i for i in range(len(PDF_QUERIES)) if i % n_folds == fold]
        nb = GaussianNB().fit(
            np.vstack([per_q_feats[i] for i in train_idx]),
            np.concatenate([per_q_labels[i] for i in train_idx]),
        )
        for qi in test_idx:
            t0 = time.perf_counter()
            scores = nb.predict_log_odds(per_q_feats[qi])
            order = np.argsort(-scores)[:5]
            latencies[qi] = (time.perf_counter() - t0) * 1000
            rankings[qi] = [targets[int(i)] for i in order]

    return compute_metrics("nb_fusion", rankings, [q["expected"] for q in PDF_QUERIES], latencies)


def run_pdf_ocr_audit(pdfs: list[Path]) -> dict:
    """Audit Tesseract pass rate, SHA-256 dedup rate, and Vision-LLM fallback rate on real PDF images."""
    seen: set[str] = set()
    rows = []
    for p in pdfs:
        parsed = parse_pdf(p.read_bytes())
        for img in parsed.images:
            import hashlib

            digest = hashlib.sha256(img.data).hexdigest()
            is_dup = digest in seen
            seen.add(digest)
            if is_dup:
                rows.append({"file": p.name, "page": img.page, "status": "cached_dup", "conf": 0.0, "chars": 0, "ms": 0.0})
                continue
            t0 = time.perf_counter()
            res = run_tesseract(img.data)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            passed = res.confidence >= 60.0 and len(res.text) >= 20
            rows.append(
                {
                    "file": p.name,
                    "page": img.page,
                    "status": "tesseract_ok" if passed else "llm_fallback",
                    "conf": round(res.confidence, 1),
                    "chars": len(res.text),
                    "ms": ms,
                }
            )
    total = len(rows)
    tess = sum(1 for r in rows if r["status"] == "tesseract_ok")
    dups = sum(1 for r in rows if r["status"] == "cached_dup")
    fb = sum(1 for r in rows if r["status"] == "llm_fallback")
    return {"total": total, "tesseract_ok": tess, "cached_dup": dups, "llm_fallback": fb, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-dir", type=Path, default=Path("../data/samples"))
    parser.add_argument("--layout", choices=["text", "markdown"], default="text")
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--ocr-audit", action="store_true")
    args = parser.parse_args()

    pdfs = sorted(args.samples_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs in {args.samples_dir}. Run: python scripts/fetch_samples.py")

    async def _ingest_all():
        ing = Ingestor(Settings(llm_fallback_enabled=False, pdf_layout_mode=args.layout), None)
        chunks = []
        for p in pdfs:
            res = await ing.ingest("pdf", p.read_bytes(), p.name)
            chunks.extend(res.chunks)
        return chunks

    all_chunks = asyncio.run(_ingest_all())
    expected = [q["expected"] for q in PDF_QUERIES]

    with tempfile.TemporaryDirectory(prefix="rag-pdf-eval-") as tmp:
        store = LocalHybridStore(Settings(data_dir=tmp))
        store.add(all_chunks)

        configs = [("bm25", "bm25", False), ("dense", "dense", False), ("hybrid", "hybrid", False)]
        results: list[RetrievalMetrics] = []
        for label, mode, use_rerank in configs:
            rankings, latencies = [], []
            for q in PDF_QUERIES:
                t0 = time.perf_counter()
                hits, _ = store.search(q["query"], top_k=5, mode=mode, rerank=use_rerank)
                latencies.append((time.perf_counter() - t0) * 1000)
                rankings.append([_chunk_target(c.filename, c.page) for c, _, _ in hits])
            results.append(compute_metrics(label, rankings, expected, latencies))

        results.append(_run_nb_cv_pdf(store))

        if args.rerank:
            rankings, latencies = [], []
            for q in PDF_QUERIES:
                t0 = time.perf_counter()
                hits, _ = store.search(q["query"], top_k=5, mode="hybrid", rerank=True)
                latencies.append((time.perf_counter() - t0) * 1000)
                rankings.append([_chunk_target(c.filename, c.page) for c, _, _ in hits])
            results.append(compute_metrics("hybrid+rerank", rankings, expected, latencies))

    print(f"=== Real-PDF Page-Level Ablation (layout={args.layout}, {len(PDF_QUERIES)} queries, {len(all_chunks)} chunks, {len(pdfs)} PDFs) ===")
    print(f"{'Mode':<14} {'R@1':>6} {'R@3':>6} {'R@5':>6} {'MRR@5':>7} {'p50ms':>7} {'p95ms':>7}")
    by_mode = {m.mode: m for m in results}
    for m in results:
        print(
            f"{m.mode:<14} {m.recall_at_1:>6.3f} {m.recall_at_3:>6.3f} "
            f"{m.recall_at_5:>6.3f} {m.mrr_at_5:>7.3f} {m.p50_ms:>7.2f} {m.p95_ms:>7.2f}"
        )

    for a, b in [("bm25", "hybrid"), ("bm25", "nb_fusion")] + ([("hybrid", "hybrid+rerank")] if args.rerank else []):
        boot = paired_bootstrap(by_mode[a].per_query_rr, by_mode[b].per_query_rr)
        print(
            f"Paired bootstrap MRR@5 ({b} - {a}): delta={boot['delta']:+.4f} "
            f"95% CI [{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}] p={boot['p_value']:.4f}"
        )

    if args.ocr_audit:
        audit = run_pdf_ocr_audit(pdfs)
        print(
            f"\n=== Real-PDF Image OCR Audit ({audit['total']} embedded images) ===\n"
            f"tesseract_ok={audit['tesseract_ok']}  cached_dup={audit['cached_dup']}  llm_fallback={audit['llm_fallback']}"
        )


if __name__ == "__main__":
    main()
