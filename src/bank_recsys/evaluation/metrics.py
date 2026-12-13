"""Ranking metrics, computed per customer.

Every model produces a score matrix of shape (customers, products). Products the
customer already holds in month t are scored -inf so they can never be recommended.
"""

import numpy as np

EMPTY = -1  # marks a recommendation slot with no eligible product left


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of each customer's k highest-scoring products, best first.

    Ties keep product-column order (stable sort), so results are reproducible.
    A slot whose score is -inf is returned as EMPTY instead of a product.
    """
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    picked = np.take_along_axis(scores, order, axis=1)
    return np.where(np.isneginf(picked), EMPTY, order)


def average_precision_at_k(recommended: np.ndarray, actual: np.ndarray, k: int) -> np.ndarray:
    """Average precision at k for each customer (the Kaggle MAP@k definition).

    recommended: (customers, k) product indices, best first, EMPTY for unused slots.
    actual:      (customers, products) 1 where the customer really added the product.

    AP = sum over hit positions i of precision@i, divided by min(k, number of adds).
    A customer with no adds scores 0.
    """
    recommended = recommended[:, :k]
    filled = recommended != EMPTY
    hits = (
        np.take_along_axis(actual, np.where(filled, recommended, 0), axis=1).astype(bool) & filled
    )
    precision_at_i = np.cumsum(hits, axis=1) / np.arange(1, recommended.shape[1] + 1)
    n_actual = actual.sum(axis=1)
    denominator = np.minimum(n_actual, k)
    ap = (precision_at_i * hits).sum(axis=1) / np.where(denominator > 0, denominator, 1)
    return np.where(n_actual > 0, ap, 0.0)


def ndcg_at_k(recommended: np.ndarray, actual: np.ndarray, k: int) -> np.ndarray:
    """Normalised discounted cumulative gain at k for each customer.

    DCG  = sum over hit positions i of 1 / log2(i + 1), so earlier hits count more.
    NDCG = DCG / the DCG of a perfect list, which puts every add at the top.
    A customer with no adds scores 0.
    """
    recommended = recommended[:, :k]
    filled = recommended != EMPTY
    hits = (
        np.take_along_axis(actual, np.where(filled, recommended, 0), axis=1).astype(bool) & filled
    )
    discounts = 1.0 / np.log2(np.arange(2, recommended.shape[1] + 2))
    dcg = (hits * discounts).sum(axis=1)
    n_ideal_hits = np.minimum(actual.sum(axis=1), k).astype(int)
    ideal_dcg = np.concatenate([[0.0], np.cumsum(1.0 / np.log2(np.arange(2, k + 2)))])[n_ideal_hits]
    return np.divide(dcg, ideal_dcg, out=np.zeros(len(dcg)), where=ideal_dcg > 0)


def hit_at_k(recommended: np.ndarray, actual: np.ndarray, k: int) -> np.ndarray:
    """1.0 for each customer with at least one added product in their top k, else 0.0."""
    recommended = recommended[:, :k]
    filled = recommended != EMPTY
    hits = (
        np.take_along_axis(actual, np.where(filled, recommended, 0), axis=1).astype(bool) & filled
    )
    return hits.any(axis=1).astype(float)
