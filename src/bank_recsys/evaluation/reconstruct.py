"""Recover each customer's hit pattern from saved AP@k and NDCG@k, without any model.

A hit pattern says which of the k recommendation slots held a product the
customer really added. Given the number of adds, every possible pattern has its
own (AP@k, NDCG@k) pair, so the saved pair identifies the pattern exactly.
That lets metrics at a smaller cut-off (MAP@3, Hit@1, ...) be computed from the
saved per-customer scores alone, with no re-scoring.
"""

from itertools import product

import numpy as np

TOLERANCE = 1e-9


def metrics_from_hits(hits: np.ndarray, n_actual: np.ndarray, k: int) -> dict[str, np.ndarray]:
    """AP@k, NDCG@k and Hit@k per customer from a (customers, slots) hit pattern."""
    hits = hits[:, :k].astype(float)
    positions = np.arange(1, hits.shape[1] + 1)
    best = np.minimum(n_actual, k).astype(int)
    safe = np.where(best > 0, best, 1)
    ap = (np.cumsum(hits, axis=1) / positions * hits).sum(axis=1) / safe
    discounts = 1.0 / np.log2(positions + 1)
    ideal = np.concatenate([[0.0], np.cumsum(1.0 / np.log2(np.arange(2, k + 2)))])[best]
    ndcg = np.divide(
        (hits * discounts).sum(axis=1), ideal, out=np.zeros(len(hits)), where=ideal > 0
    )
    return {"ap": np.where(best > 0, ap, 0.0), "ndcg": ndcg, "hit": hits.any(axis=1).astype(float)}


def pattern_table(n_best: int, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every hit pattern possible with `n_best` = min(adds, k), and its AP@k and NDCG@k."""
    patterns = np.array([p for p in product([0, 1], repeat=k) if sum(p) <= n_best])
    scores = metrics_from_hits(patterns, np.full(len(patterns), n_best), k)
    return patterns, scores["ap"], scores["ndcg"]


def hits_from_scores(ap: np.ndarray, ndcg: np.ndarray, n_actual: np.ndarray, k: int) -> np.ndarray:
    """(customers, k) hit pattern that produced each customer's saved AP@k and NDCG@k.

    Raises if any customer matches no pattern or more than one, so a wrong
    reconstruction cannot pass silently.
    """
    hits = np.zeros((len(ap), k), dtype=np.int8)
    best = np.minimum(n_actual, k)
    for n_best in np.unique(best[best > 0]):
        rows = np.flatnonzero(best == n_best)
        patterns, table_ap, table_ndcg = pattern_table(int(n_best), k)
        match = (np.abs(ap[rows, None] - table_ap) < TOLERANCE) & (
            np.abs(ndcg[rows, None] - table_ndcg) < TOLERANCE
        )
        if not (match.sum(axis=1) == 1).all():
            raise ValueError(f"Saved scores do not identify one hit pattern (adds={n_best}).")
        hits[rows] = patterns[match.argmax(axis=1)]
    return hits
