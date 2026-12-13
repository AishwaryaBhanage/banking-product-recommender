"""Unit tests for the ranking metric and the two rule-based baselines."""

import numpy as np
import polars as pl
import pytest

from bank_recsys.evaluation.metrics import EMPTY, average_precision_at_k, top_k
from bank_recsys.models.baselines import fit_popularity, popularity_scores, reactivation_scores

NAN = np.nan


def test_average_precision_matches_hand_computed_values() -> None:
    actual = np.array(
        [
            [0, 1, 0, 0],  # added product 1 only
            [1, 0, 1, 0],  # added products 0 and 2
            [0, 0, 0, 0],  # added nothing
            [0, 0, 0, 1],  # added product 3, which is never recommended
        ]
    )
    recommended = np.array([[0, 1, 2], [0, 1, 2], [0, 1, 2], [0, 1, 2]])
    ap = average_precision_at_k(recommended, actual, k=3)
    # Row 0: hit at position 2 -> (1/2) / 1.   Row 1: hits at 1 and 3 -> (1 + 2/3) / 2.
    assert ap == pytest.approx([0.5, (1 + 2 / 3) / 2, 0.0, 0.0])


def test_average_precision_ignores_empty_slots() -> None:
    actual = np.array([[1, 0, 0]])
    recommended = np.array([[EMPTY, EMPTY, 0]])
    assert average_precision_at_k(recommended, actual, k=3) == pytest.approx([1 / 3])


def test_top_k_orders_by_score_and_marks_ineligible_slots_empty() -> None:
    scores = np.array([[0.1, 0.9, 0.5, -np.inf], [-np.inf, -np.inf, 0.2, -np.inf]])
    assert top_k(scores, k=3).tolist() == [[1, 2, 0], [2, EMPTY, EMPTY]]


def test_fit_popularity_counts_adds_per_product() -> None:
    train = pl.LazyFrame({"add_a": [1, 0, 1], "add_b": [0, 0, 1]})
    assert fit_popularity(train, ["a", "b"]).tolist() == [2.0, 1.0]


def test_popularity_ranks_most_added_first_and_skips_held_products() -> None:
    popularity = np.array([5.0, 50.0, 20.0])
    held = np.array([[0, 0, 0], [0, 1, 0]])
    assert top_k(popularity_scores(popularity, held), k=3).tolist() == [[1, 2, 0], [2, 0, EMPTY]]


def test_reactivation_puts_lapsed_products_first_most_recent_first() -> None:
    popularity = np.array([100.0, 10.0, 1.0, 50.0])
    held = np.array([[0, 0, 0, 0]])
    # Product 1 last held 3 months ago, product 2 last month, products 0 and 3 never.
    recency = np.array([[NAN, 3.0, 1.0, NAN]])
    ranked = top_k(reactivation_scores(popularity, held, recency, window=5), k=4)
    # Lapsed first by recency (2 then 1), then the rest by popularity (0 then 3).
    assert ranked.tolist() == [[2, 1, 0, 3]]


def test_reactivation_breaks_recency_ties_by_popularity() -> None:
    popularity = np.array([1.0, 30.0, 20.0])
    recency = np.array([[2.0, 2.0, NAN]])
    held = np.zeros((1, 3), dtype=int)
    ranked = top_k(reactivation_scores(popularity, held, recency, window=5), k=3)
    assert ranked.tolist() == [[1, 0, 2]]


def test_reactivation_never_recommends_a_product_held_in_month_t() -> None:
    rng = np.random.default_rng(42)
    n_customers, n_products = 500, 24
    held = rng.integers(0, 2, size=(n_customers, n_products))
    held[0] = 1  # one customer holds everything: nothing can be recommended
    recency = rng.integers(1, 6, size=(n_customers, n_products)).astype(float)
    recency[rng.random(recency.shape) < 0.5] = NAN
    popularity = rng.integers(0, 1000, size=n_products).astype(float)

    for scores in (
        reactivation_scores(popularity, held, recency, window=5),
        popularity_scores(popularity, held),
    ):
        ranked = top_k(scores, k=7)
        filled = ranked != EMPTY
        recommended_is_held = np.take_along_axis(held, np.where(filled, ranked, 0), axis=1) == 1
        assert not (recommended_is_held & filled).any()
        assert (ranked[0] == EMPTY).all()
