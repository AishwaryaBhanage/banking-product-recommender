"""Unit tests for the add-based CF features: no pair from the future, never the row's own label."""

import numpy as np
import polars as pl
import pytest

from bank_recsys.features import MONTH
from bank_recsys.labels import add_col
from bank_recsys.models.add_cf import (
    add_cf_features,
    add_events,
    fit_add_similarity,
    recent_adds,
)

PRODUCTS = ["a", "b", "c", "d"]
T = 100  # the row's month, as a month index
WINDOW = 5


def random_events(seed: int, first: int = T - 8, last: int = T + 2, n: int = 300) -> pl.DataFrame:
    """Random add events: `n` customers, one event row per (customer, pair)."""
    rng = np.random.default_rng(seed)
    months = np.repeat(np.arange(first, last + 1), n)
    flags = (rng.random((len(months), len(PRODUCTS))) < 0.2).astype(np.int8)
    frame = pl.DataFrame(
        {"customer_id": np.tile(np.arange(n), last - first + 1), MONTH: months}
        | {add_col(p): flags[:, j] for j, p in enumerate(PRODUCTS)}
    )
    return frame.filter(pl.sum_horizontal(pl.exclude("customer_id", MONTH)) > 0)


def replace_from(events: pl.DataFrame, first_pair: int, seed: int) -> pl.DataFrame:
    """The same events before `first_pair`, completely different ones from it onwards."""
    return pl.concat(
        [events.filter(pl.col(MONTH) < first_pair), random_events(seed, first=first_pair)]
    )


def test_similarity_and_features_match_hand_computed_values() -> None:
    events = pl.DataFrame(
        {
            "customer_id": [1, 1, 2, 3, 3],
            MONTH: [T - 4, T - 3, T - 3, T - 2, T - 1],
            add_col("a"): [1, 0, 1, 1, 0],
            add_col("b"): [0, 1, 1, 0, 0],
            add_col("c"): [0, 0, 0, 0, 1],
            add_col("d"): [0, 0, 0, 0, 0],
        }
    )
    # Pairs up to T-2: customers 1 and 2 added a and b, customer 3 added only a.
    similarity = fit_add_similarity(events, T, PRODUCTS)
    assert similarity[0, 1] == pytest.approx(2 / np.sqrt(3 * 2))
    assert similarity[2].tolist() == [0.0, 0.0, 0.0, 0.0]  # c was added at T-1: too late

    features = add_cf_features(events, pl.Series([3, 99]), T, PRODUCTS, WINDOW)
    assert features.shape == (2, 5)
    # Customer 3 recently added a and c; only a has neighbours, and b is its neighbour.
    assert features[0].tolist() == pytest.approx([0.0, similarity[0, 1], 0.0, 0.0, 0.0])
    # Customer 99 has no add events: all scores 0 and the flag is set.
    assert features[1].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0]


def test_similarity_for_month_t_uses_no_pair_ending_at_t_or_later() -> None:
    events = random_events(seed=1)
    # Pair T-1 ends at T, pair T ends at T+1, and so on: replace all of them.
    other = replace_from(events, first_pair=T - 1, seed=2)
    assert np.array_equal(
        fit_add_similarity(events, T, PRODUCTS), fit_add_similarity(other, T, PRODUCTS)
    )
    # A pair that ended before T does feed the matrix.
    earlier = replace_from(events, first_pair=T - 2, seed=3)
    assert not np.array_equal(
        fit_add_similarity(events, T, PRODUCTS), fit_add_similarity(earlier, T, PRODUCTS)
    )


def test_a_rows_own_label_never_feeds_its_feature() -> None:
    events = random_events(seed=4)
    ids = pl.Series(np.arange(300))
    # Pair T is the row's own label. Replace it and everything after it.
    other = replace_from(events, first_pair=T, seed=5)
    assert np.array_equal(
        add_cf_features(events, ids, T, PRODUCTS, WINDOW),
        add_cf_features(other, ids, T, PRODUCTS, WINDOW),
    )
    # The feature is alive: the customer's adds in pair T-1 do change it.
    changed = replace_from(events, first_pair=T - 1, seed=6)
    assert not np.array_equal(
        recent_adds(events, ids, T, PRODUCTS, WINDOW),
        recent_adds(changed, ids, T, PRODUCTS, WINDOW),
    )


def test_recent_adds_use_only_the_window_and_keep_row_order() -> None:
    events = pl.DataFrame(
        {
            "customer_id": [7, 7, 8],
            MONTH: [T - WINDOW - 1, T - WINDOW, T - 1],
            add_col("a"): [1, 0, 0],  # too old: outside the window
            add_col("b"): [0, 1, 0],
            add_col("c"): [0, 0, 1],
            add_col("d"): [0, 0, 0],
        }
    )
    recent = recent_adds(events, pl.Series([8, 5, 7]), T, PRODUCTS, WINDOW)
    assert recent.tolist() == [[0, 0, 1, 0], [0, 0, 0, 0], [0, 1, 0, 0]]


def test_add_events_never_loads_pairs_after_the_cutoff() -> None:
    labels = pl.DataFrame(
        {
            "customer_id": [1, 2, 3, 4],
            "date": pl.Series(
                ["2016-01-28", "2016-02-28", "2016-03-28", "2016-02-28"]
            ).str.to_date(),
            add_col("a"): [1, 1, 1, 0],
            add_col("b"): [0, 0, 0, 0],
            add_col("c"): [0, 0, 0, 0],
            add_col("d"): [0, 0, 0, 0],
        }
    )
    events = add_events(labels.lazy(), last_pair=2016 * 12 + 2, product_cols=PRODUCTS)
    # March is after the cutoff; customer 4 added nothing.
    assert sorted(events["customer_id"].to_list()) == [1, 2]
