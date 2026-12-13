"""Item-item collaborative filtering from product co-occurrence.

Built from month-t HOLDINGS only ("which products sit together in a wallet").
No add labels are used, and only rows from the requested splits are read.
"""

from collections.abc import Sequence

import numpy as np
import polars as pl

from bank_recsys.data.schema import PRODUCT_COLS


def cf_col(product: str) -> str:
    """Name of the hybrid model's CF feature for a product."""
    return f"cf_score_{product}"


def cooccurrence(held: np.ndarray, chunk_rows: int = 1_000_000) -> np.ndarray:
    """(products, products) counts of rows holding both products. Diagonal = holders."""
    n_products = held.shape[1]
    counts = np.zeros((n_products, n_products))
    for start in range(0, len(held), chunk_rows):
        chunk = held[start : start + chunk_rows].astype(np.float64)
        counts += chunk.T @ chunk
    return counts


def cosine_similarity(counts: np.ndarray) -> np.ndarray:
    """Cosine similarity between product columns: both / sqrt(holders_a * holders_b).

    A product is not its own neighbour (diagonal = 0), and a product nobody
    holds has similarity 0 with everything.
    """
    norms = np.sqrt(np.diag(counts))
    denominator = np.outer(norms, norms)
    similarity = np.divide(counts, denominator, out=np.zeros_like(counts), where=denominator > 0)
    np.fill_diagonal(similarity, 0.0)
    return similarity


def fit_similarity(
    dataset: pl.LazyFrame, splits: Sequence[str], product_cols: Sequence[str] = PRODUCT_COLS
) -> np.ndarray:
    """Product similarity learned from the month-t holdings of rows in `splits` only."""
    held = dataset.filter(pl.col("split").is_in(list(splits))).select(product_cols).collect()
    return cosine_similarity(cooccurrence(held.to_numpy()))


def cf_scores(held: np.ndarray, similarity: np.ndarray) -> np.ndarray:
    """Score(p) = sum of similarity between p and every product held in month t.

    The only customer information used is `held`, the month-t holdings.
    """
    return held.astype(np.float64) @ similarity
