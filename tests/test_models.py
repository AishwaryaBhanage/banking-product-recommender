"""Unit tests for collaborative filtering, LightGBM, the hybrid and the shared scoring path."""

import numpy as np
import polars as pl
import pytest

from bank_recsys.data.schema import PRODUCT_COLS
from bank_recsys.evaluation.metrics import EMPTY, ndcg_at_k, top_k
from bank_recsys.features import any_col, lag1_col, recency_col
from bank_recsys.labels import add_col
from bank_recsys.models.baselines import fit_popularity
from bank_recsys.models.cf import cf_scores, cooccurrence, cosine_similarity, fit_similarity
from bank_recsys.models.gbm import (
    add_rows,
    feature_matrix,
    feature_names,
    hybrid_feature_names,
    train_gbm,
)
from bank_recsys.models.predict import MODEL_NAMES, Models, hybrid_matrix, score_models

WINDOW = 5
N_PRODUCTS = len(PRODUCT_COLS)
SEGMENTS = ["01 - TOP", "02 - PARTICULARES", "03 - UNIVERSITARIO", None]


def make_dataset(n_rows: int, seed: int, split: str = "train") -> pl.DataFrame:
    """A random table with every column the real dataset has."""
    rng = np.random.default_rng(seed)

    def flags(p: float) -> np.ndarray:
        return (rng.random((n_rows, N_PRODUCTS)) < p).astype(np.int8)

    held = flags(0.3)
    adds = flags(0.15) * (1 - held)  # an add is only possible for a product not held
    recency = np.where(
        rng.random((n_rows, N_PRODUCTS)) < 0.3, rng.integers(1, 6, (n_rows, N_PRODUCTS)), np.nan
    )
    columns: dict[str, object] = {
        "customer_id": np.arange(n_rows, dtype=np.int32),
        "age": rng.integers(18, 90, n_rows).astype(np.int16),
        "tenure_months": rng.integers(0, 200, n_rows).astype(np.int32),
        "income": np.where(rng.random(n_rows) < 0.2, np.nan, rng.normal(1e5, 3e4, n_rows)),
        "segment": [SEGMENTS[i] for i in rng.integers(0, 4, n_rows)],
        "is_active": rng.integers(0, 2, n_rows).astype(np.int8),
        "joined_recently": rng.integers(0, 2, n_rows).astype(np.int8),
        "income_missing": rng.integers(0, 2, n_rows).astype(np.int8),
        "history_months": rng.integers(0, 6, n_rows).astype(np.int8),
        "split": [split] * n_rows,
    }
    for j, p in enumerate(PRODUCT_COLS):
        columns[p] = held[:, j]
        columns[add_col(p)] = adds[:, j]
        columns[lag1_col(p)] = flags(0.3)[:, j]
        columns[any_col(p, WINDOW)] = flags(0.4)[:, j]
        columns[recency_col(p)] = recency[:, j]
    return pl.DataFrame(columns).with_columns(
        pl.sum_horizontal([add_col(p) for p in PRODUCT_COLS]).alias("n_adds")
    )


def arrays(frame: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    held = frame.select(PRODUCT_COLS).to_numpy()
    adds = frame.select([add_col(p) for p in PRODUCT_COLS]).to_numpy()
    return held, adds


@pytest.fixture(scope="module")
def trained() -> tuple[Models, pl.DataFrame]:
    """Tiny versions of all five models, trained on random data."""
    train, valid = make_dataset(600, seed=1), make_dataset(300, seed=2, split="validation")
    similarity = fit_similarity(pl.concat([train, valid]).lazy(), ["train"])
    popularity = fit_popularity(train.lazy())

    def fit(with_cf: bool):
        matrices = []
        for frame in (train, valid):
            held, adds = arrays(frame)
            x = feature_matrix(frame, PRODUCT_COLS, WINDOW)
            x = hybrid_matrix(x, held, similarity) if with_cf else x
            matrices.extend(add_rows(x, adds))
        names = hybrid_feature_names() if with_cf else feature_names()
        return train_gbm(
            *matrices,
            names,
            n_classes=N_PRODUCTS,
            params={"num_leaves": 4, "min_child_samples": 5},
            seed=42,
            max_rounds=5,
            early_stopping_rounds=3,
        )

    return Models(popularity, similarity, fit(False), fit(True)), valid


# ---------- collaborative filtering ----------


def test_cosine_similarity_matches_hand_computed_values() -> None:
    # Products 0 and 1 are always held together; product 2 never with them.
    held = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 0]])
    counts = cooccurrence(held)
    assert counts.tolist() == [[3, 2, 0], [2, 2, 0], [0, 0, 1]]
    similarity = cosine_similarity(counts)
    assert similarity[0, 1] == pytest.approx(2 / np.sqrt(3 * 2))
    assert similarity[0, 2] == 0.0
    assert np.diag(similarity).tolist() == [0.0, 0.0, 0.0]
    assert np.allclose(similarity, similarity.T)


def test_cooccurrence_is_the_same_when_computed_in_chunks() -> None:
    held = np.random.default_rng(0).integers(0, 2, size=(1000, 6))
    assert np.array_equal(cooccurrence(held, chunk_rows=64), cooccurrence(held))


def test_cf_score_is_the_sum_of_similarity_to_held_products() -> None:
    similarity = np.array([[0.0, 0.5, 0.2], [0.5, 0.0, 0.1], [0.2, 0.1, 0.0]])
    held = np.array([[1, 1, 0], [0, 0, 0]])
    scores = cf_scores(held, similarity)
    assert scores[0].tolist() == pytest.approx([0.5, 0.5, 0.3])
    assert scores[1].tolist() == [0.0, 0.0, 0.0]  # holds nothing -> no neighbours


def test_cf_never_uses_months_after_training() -> None:
    train = make_dataset(400, seed=3, split="train")
    later_a = pl.concat(
        [make_dataset(400, seed=4, split="validation"), make_dataset(400, seed=5, split="test")]
    )
    # A completely different validation and test period: everybody holds everything.
    later_b = later_a.with_columns([pl.lit(1, dtype=pl.Int8).alias(p) for p in PRODUCT_COLS])

    only_train = fit_similarity(train.lazy(), ["train"])
    with_a = fit_similarity(pl.concat([train, later_a]).lazy(), ["train"])
    with_b = fit_similarity(pl.concat([train, later_b]).lazy(), ["train"])
    assert np.array_equal(only_train, with_a)
    assert np.array_equal(only_train, with_b)


def test_cf_uses_holdings_not_add_labels() -> None:
    train = make_dataset(400, seed=6)
    flipped = train.with_columns([(1 - pl.col(add_col(p))).alias(add_col(p)) for p in PRODUCT_COLS])
    assert np.array_equal(
        fit_similarity(train.lazy(), ["train"]), fit_similarity(flipped.lazy(), ["train"])
    )


# ---------- LightGBM and hybrid inputs ----------


def test_add_rows_gives_one_row_per_customer_added_product() -> None:
    features = np.array([[10.0], [20.0], [30.0]])
    adds = np.array([[0, 1, 1], [0, 0, 0], [1, 0, 0]])  # customer 0 adds two, customer 1 none
    rows, target = add_rows(features, adds)
    assert rows.ravel().tolist() == [10.0, 10.0, 30.0]
    assert target.tolist() == [1, 2, 0]


def test_feature_matrix_has_80_columns_and_no_label_or_future_column() -> None:
    frame = make_dataset(50, seed=7)
    names = feature_names(PRODUCT_COLS, WINDOW)
    assert len(names) == 80
    assert len(hybrid_feature_names(PRODUCT_COLS, WINDOW)) == 104
    assert not any(n.startswith(("add_", "recency_")) or n in ("n_adds", "split") for n in names)
    x = feature_matrix(frame, PRODUCT_COLS, WINDOW)
    assert x.shape == (50, 80)
    # Segment is encoded with the fixed mapping; a missing segment stays missing.
    segment = x[:, names.index("segment")]
    assert set(np.unique(segment[~np.isnan(segment)])) <= {0.0, 1.0, 2.0}
    assert np.isnan(segment).sum() == frame["segment"].null_count()


def test_hybrid_cf_features_are_read_only_from_month_t_holdings() -> None:
    frame = make_dataset(200, seed=8)
    similarity = fit_similarity(make_dataset(300, seed=9).lazy(), ["train"])
    held, _ = arrays(frame)
    x = feature_matrix(frame, PRODUCT_COLS, WINDOW)
    cf_part = hybrid_matrix(x, held, similarity)[:, x.shape[1] :]

    # The 24 CF columns are exactly "month-t holdings x similarity" ...
    assert cf_part.shape == (200, N_PRODUCTS)
    assert np.allclose(cf_part, held @ similarity, atol=1e-5)

    # ... so changing every lag, history and label column leaves them untouched,
    other = frame.with_columns(
        [(1 - pl.col(c(p))).alias(c(p)) for p in PRODUCT_COLS for c in (lag1_col, add_col)]
        + [(1 - pl.col(any_col(p, WINDOW))).alias(any_col(p, WINDOW)) for p in PRODUCT_COLS]
    )
    other_held, _ = arrays(other)
    other_cf = hybrid_matrix(feature_matrix(other, PRODUCT_COLS, WINDOW), other_held, similarity)
    assert np.array_equal(other_cf[:, x.shape[1] :], cf_part)

    # ... while changing a month-t holding does change them.
    changed = held.copy()
    changed[:, 0] = 1 - changed[:, 0]
    assert not np.array_equal(hybrid_matrix(x, changed, similarity)[:, x.shape[1] :], cf_part)


# ---------- shared scoring path ----------


def test_every_model_returns_a_masked_customers_by_products_matrix(trained) -> None:
    models, frame = trained
    held, _ = arrays(frame)
    scores = score_models(frame, models, PRODUCT_COLS, WINDOW)
    assert list(scores) == MODEL_NAMES
    for name, matrix in scores.items():
        assert matrix.shape == (frame.height, N_PRODUCTS), name
        assert np.isneginf(matrix[held == 1]).all(), name
        assert np.isfinite(matrix[held == 0]).all(), name


def test_no_model_recommends_a_product_already_held(trained) -> None:
    models, frame = trained
    # Make the first customer hold everything: no model may recommend anything to them.
    frame = frame.with_columns(
        [
            pl.when(pl.col("customer_id") == 0).then(1).otherwise(pl.col(p)).cast(pl.Int8).alias(p)
            for p in PRODUCT_COLS
        ]
    )
    held, _ = arrays(frame)
    for name, matrix in score_models(frame, models, PRODUCT_COLS, WINDOW).items():
        ranked = top_k(matrix, k=7)
        filled = ranked != EMPTY
        recommended_is_held = np.take_along_axis(held, np.where(filled, ranked, 0), axis=1) == 1
        assert not (recommended_is_held & filled).any(), name
        assert (ranked[0] == EMPTY).all(), name


def test_training_is_reproducible_with_a_fixed_seed(trained) -> None:
    models, frame = trained
    first = score_models(frame, models, PRODUCT_COLS, WINDOW)
    second = score_models(frame, models, PRODUCT_COLS, WINDOW)
    for name in MODEL_NAMES:
        assert np.array_equal(first[name], second[name]), name


# ---------- NDCG ----------


def test_ndcg_matches_hand_computed_values() -> None:
    actual = np.array(
        [
            [1, 0, 0, 0],  # one add, recommended first -> perfect
            [0, 1, 0, 0],  # one add, recommended second
            [1, 0, 1, 0],  # two adds, recommended first and third
            [0, 0, 0, 0],  # no adds
            [0, 0, 0, 1],  # one add, never recommended
        ]
    )
    recommended = np.tile([0, 1, 2], (5, 1))
    ndcg = ndcg_at_k(recommended, actual, k=3)
    two_hits = (1 + 1 / np.log2(4)) / (1 + 1 / np.log2(3))
    assert ndcg == pytest.approx([1.0, 1 / np.log2(3), two_hits, 0.0, 0.0])
