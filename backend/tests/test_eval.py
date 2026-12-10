from eval.run_eval import compute_metrics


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
