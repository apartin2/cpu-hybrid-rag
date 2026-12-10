def rrf_fuse(rankings: dict[str, list[str]], k: int = 60) -> list[tuple[str, float, list[str]]]:
    """Reciprocal Rank Fusion. rankings: retriever name -> ordered chunk ids.
    Returns (chunk_id, fused_score, retrievers_that_matched), best first."""
    scores: dict[str, float] = {}
    matched: dict[str, list[str]] = {}
    for name, ids in rankings.items():
        for rank, cid in enumerate(ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            matched.setdefault(cid, []).append(name)
    return [(cid, s, matched[cid]) for cid, s in sorted(scores.items(), key=lambda x: -x[1])]
