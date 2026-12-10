"""Retrieval ablation (BM25 vs dense vs hybrid, optional rerank) & OCR tiering cost comparison."""

import argparse
import asyncio
import io
import random
import statistics
import tempfile
import time
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont

from app.config import Settings
from app.index.local import Embedder, LocalHybridStore, Reranker
from app.ingest.ocr import run_tesseract
from app.ingest.pipeline import Chunk, Ingestor
from app.llm.base import ImageAnalysis

from .dataset import CORPUS, QUERIES


@dataclass
class RetrievalMetrics:
    mode: str
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr_at_5: float
    p50_ms: float
    p95_ms: float
    per_query_rr: list[float]


def _dedup_doc_ids(docs: list[str]) -> list[str]:
    seen: list[str] = []
    for d in docs:
        if d not in seen:
            seen.append(d)
    return seen


def compute_metrics(
    mode: str, rankings: list[list[str]], expected: list[str], latencies: list[float]
) -> RetrievalMetrics:
    r1 = r3 = r5 = 0.0
    rr_list: list[float] = []
    n = len(expected)
    for docs, target in zip(rankings, expected, strict=True):
        seen = _dedup_doc_ids(docs)
        if target in seen[:1]:
            r1 += 1
        if target in seen[:3]:
            r3 += 1
        if target in seen[:5]:
            r5 += 1
        rr = 1.0 / (seen[:5].index(target) + 1) if target in seen[:5] else 0.0
        rr_list.append(rr)
    lat_sorted = sorted(latencies)
    p50 = statistics.median(lat_sorted)
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))]
    return RetrievalMetrics(
        mode=mode,
        recall_at_1=round(r1 / n, 3),
        recall_at_3=round(r3 / n, 3),
        recall_at_5=round(r5 / n, 3),
        mrr_at_5=round(sum(rr_list) / n, 3),
        p50_ms=round(p50, 2),
        p95_ms=round(p95, 2),
        per_query_rr=rr_list,
    )


def paired_bootstrap(
    scores_a: list[float], scores_b: list[float], n_resamples: int = 1000, seed: int = 42
) -> dict[str, float]:
    """Paired bootstrap test for mean(scores_b - scores_a). Returns delta, 95% CI, and two-sided p."""
    if len(scores_a) != len(scores_b) or not scores_a:
        raise ValueError("scores must be non-empty and of equal length")
    diffs = [b - a for a, b in zip(scores_a, scores_b, strict=True)]
    n = len(diffs)
    observed = sum(diffs) / n
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    ci_low = means[int(0.025 * n_resamples)]
    ci_high = means[int(0.975 * n_resamples)]
    # One-sided proportion against 0, doubled for two-sided p-value
    p_one = sum(1 for m in means if (m <= 0 if observed >= 0 else m >= 0)) / n_resamples
    return {
        "delta": round(observed, 4),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
        "p_value": round(min(1.0, 2 * p_one), 4),
    }


def run_retrieval_eval(
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    include_rerank: bool = False,
) -> list[RetrievalMetrics]:
    with tempfile.TemporaryDirectory(prefix="rag-eval-") as tmp:
        settings = Settings(data_dir=tmp)
        store = LocalHybridStore(settings, embedder=embedder, reranker=reranker)
        chunks = [
            Chunk(
                chunk_id=f"{d['doc_id']}-0",
                doc_id=d["doc_id"],
                filename=d["filename"],
                page=None,
                text=d["text"],
                source="text",
                meta={},
            )
            for d in CORPUS
        ]
        store.add(chunks)

        expected = [q["expected_doc"] for q in QUERIES]
        configs: list[tuple[str, str, bool]] = [
            ("bm25", "bm25", False),
            ("dense", "dense", False),
            ("hybrid", "hybrid", False),
        ]
        if include_rerank:
            configs.append(("hybrid+rerank", "hybrid", True))

        results: list[RetrievalMetrics] = []
        for label, mode, use_rerank in configs:
            rankings: list[list[str]] = []
            latencies: list[float] = []
            for q in QUERIES:
                t0 = time.perf_counter()
                hits, _ = store.search(q["query"], top_k=5, mode=mode, rerank=use_rerank)
                latencies.append((time.perf_counter() - t0) * 1000)
                rankings.append([c.doc_id for c, _, _ in hits])
            results.append(compute_metrics(label, rankings, expected, latencies))
        return results


def _png_text(text: str) -> bytes:
    img = Image.new("RGB", (900, 140), "white")
    ImageDraw.Draw(img).text((20, 40), text, fill="black", font=ImageFont.load_default(size=44))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _png_chart() -> bytes:
    img = Image.new("RGB", (400, 260), "white")
    d = ImageDraw.Draw(img)
    for i, h in enumerate((70, 140, 200, 110)):
        d.rectangle((40 + i * 85, 240 - h, 100 + i * 85, 240), fill=(30, 90, 200))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


class _CountingStubLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def analyze_image(self, data: bytes, mime_type: str) -> ImageAnalysis:
        self.calls += 1
        return ImageAnalysis(caption="Bar chart of channel spend", text="Q1-Q4", tags=["chart"])

    async def generate(self, prompt: str) -> str:
        return ""


def run_ocr_cost_eval(cost_per_1k_vision_calls: float = 0.30) -> dict[str, dict]:
    """Compare ocr_only, llm_only, and tiered (80% readable text, 20% unreadable charts)."""
    samples = [
        *[("image", _png_text(f"Quarterly metric row {i}"), f"text-{i}.png") for i in range(8)],
        *[("image", _png_chart(), f"chart-{i}.png") for i in range(2)],
    ]
    n = len(samples)

    async def _measure(strategy: str) -> dict:
        llm = _CountingStubLLM()
        ing = Ingestor(
            Settings(
                ocr_min_confidence=60.0 if strategy == "tiered" else 101.0,
                llm_fallback_enabled=(strategy != "ocr_only"),
            ),
            llm if strategy != "ocr_only" else None,
        )
        t0 = time.perf_counter()
        covered = 0
        for kind, data, name in samples:
            if strategy == "llm_only":
                await llm.analyze_image(data, "image/png")
                covered += 1
            else:
                res = await ing.ingest(kind, data, name)
                covered += int(bool(res.chunks and res.chunks[0].text.strip()))
        ms = (time.perf_counter() - t0) * 1000
        llm_pct = (llm.calls / n) * 100
        est_cost = (llm.calls / n) * cost_per_1k_vision_calls
        return {
            "llm_calls": llm.calls,
            "llm_pct": round(llm_pct, 1),
            "coverage_pct": round((covered / n) * 100, 1),
            "est_cost_per_1k_images_usd": round(est_cost, 3),
            "local_cpu_ms": round(ms, 1),
        }

    run_tesseract(samples[0][1])
    return {
        "ocr_only": asyncio.run(_measure("ocr_only")),
        "llm_only": asyncio.run(_measure("llm_only")),
        "tiered": asyncio.run(_measure("tiered")),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rerank", action="store_true", help="Also benchmark CPU cross-encoder reranking")
    args = parser.parse_args()

    print(f"=== Retrieval Ablation ({len(QUERIES)} queries, {len(CORPUS)} docs) ===")
    print(f"{'Mode':<14} {'R@1':>6} {'R@3':>6} {'R@5':>6} {'MRR@5':>7} {'p50ms':>7} {'p95ms':>7}")
    results = run_retrieval_eval(include_rerank=args.rerank)
    by_mode = {m.mode: m for m in results}
    for m in results:
        print(
            f"{m.mode:<14} {m.recall_at_1:>6.3f} {m.recall_at_3:>6.3f} "
            f"{m.recall_at_5:>6.3f} {m.mrr_at_5:>7.3f} {m.p50_ms:>7.2f} {m.p95_ms:>7.2f}"
        )

    boot = paired_bootstrap(by_mode["bm25"].per_query_rr, by_mode["hybrid"].per_query_rr)
    print(
        f"\nPaired bootstrap MRR@5 (hybrid - bm25): delta={boot['delta']:+.4f} "
        f"95% CI [{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}] p={boot['p_value']:.4f}"
    )

    print("\n=== OCR Tiering Comparison (8 text + 2 chart images, @$0.30 / 1k vision calls) ===")
    ocr_res = run_ocr_cost_eval()
    print(f"{'Strategy':<10} {'LLM%':>6} {'Coverage%':>10} {'$/1k imgs':>10} {'CPU ms':>8}")
    for name, row in ocr_res.items():
        print(
            f"{name:<10} {row['llm_pct']:>6.1f} {row['coverage_pct']:>10.1f} "
            f"{row['est_cost_per_1k_images_usd']:>10.3f} {row['local_cpu_ms']:>8.1f}"
        )


if __name__ == "__main__":
    main()
