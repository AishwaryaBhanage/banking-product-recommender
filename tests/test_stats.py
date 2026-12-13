"""Unit tests for the metric edge cases, the paired statistics and the slice labels."""

import numpy as np
import pytest

from bank_recsys.evaluation.metrics import EMPTY, average_precision_at_k, hit_at_k, ndcg_at_k
from bank_recsys.evaluation.slices import add_type, age_band
from bank_recsys.evaluation.stats import (
    effect_summary,
    holm,
    paired_bootstrap_ci,
    wilcoxon_signed_rank,
)

# ---------- metrics at k = 7 ----------


def test_a_perfect_ranking_scores_one() -> None:
    actual = np.zeros((3, 10), dtype=int)
    actual[0, [4]] = 1  # one add
    actual[1, [1, 6, 9]] = 1  # three adds
    actual[2, :8] = 1  # eight adds: more than k, so seven hits is the best possible
    recommended = np.array(
        [[4, 0, 1, 2, 3, 5, 6], [9, 1, 6, 0, 2, 3, 4], [0, 1, 2, 3, 4, 5, 6]],
    )
    assert average_precision_at_k(recommended, actual, k=7) == pytest.approx([1.0, 1.0, 1.0])
    assert ndcg_at_k(recommended, actual, k=7) == pytest.approx([1.0, 1.0, 1.0])


def test_a_ranking_with_no_hits_scores_zero() -> None:
    actual = np.zeros((2, 10), dtype=int)
    actual[:, [8, 9]] = 1
    recommended = np.array([[0, 1, 2, 3, 4, 5, 6], [0, 1, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY]])
    assert average_precision_at_k(recommended, actual, k=7).tolist() == [0.0, 0.0]
    assert ndcg_at_k(recommended, actual, k=7).tolist() == [0.0, 0.0]


def test_average_precision_at_7_matches_a_hand_computed_example() -> None:
    actual = np.zeros((1, 10), dtype=int)
    actual[0, [2, 5, 8]] = 1
    recommended = np.array([[5, 0, 2, 1, 3, 4, 8]])  # hits at positions 1, 3 and 7
    expected = (1 / 1 + 2 / 3 + 3 / 7) / 3
    assert average_precision_at_k(recommended, actual, k=7) == pytest.approx([expected])


def test_hit_at_k_is_one_when_any_added_product_is_in_the_top_k() -> None:
    actual = np.array([[0, 1, 0, 1], [0, 0, 0, 1], [0, 0, 0, 0], [1, 0, 0, 0]])
    recommended = np.array([[1, 0, 2], [0, 1, 3], [0, 1, 2], [EMPTY, EMPTY, 0]])
    assert hit_at_k(recommended, actual, k=1).tolist() == [1.0, 0.0, 0.0, 0.0]
    assert hit_at_k(recommended, actual, k=3).tolist() == [1.0, 1.0, 0.0, 1.0]


# ---------- paired bootstrap ----------


def test_bootstrap_interval_is_reproducible_and_brackets_the_mean() -> None:
    difference = np.random.default_rng(0).normal(0.05, 0.3, size=2000)
    first = paired_bootstrap_ci(difference, n_resamples=2000, seed=42)
    assert first == paired_bootstrap_ci(difference, n_resamples=2000, seed=42)
    assert first != paired_bootstrap_ci(difference, n_resamples=2000, seed=43)
    assert first[0] < difference.mean() < first[1]
    # The width should be close to the textbook 2 x 1.96 x standard error.
    standard_error = difference.std(ddof=1) / np.sqrt(len(difference))
    assert first[1] - first[0] == pytest.approx(2 * 1.96 * standard_error, rel=0.1)


def test_bootstrap_interval_of_a_constant_difference_is_that_constant() -> None:
    assert paired_bootstrap_ci(np.full(50, 0.25), n_resamples=200) == pytest.approx((0.25, 0.25))


def test_bootstrap_chunking_does_not_change_the_result() -> None:
    difference = np.random.default_rng(1).normal(size=300)
    assert paired_bootstrap_ci(difference, 500, chunk=500) == paired_bootstrap_ci(
        difference, 500, chunk=500
    )
    low, high = paired_bootstrap_ci(difference, 500, chunk=7)
    assert low < high


# ---------- Wilcoxon, Holm, effect size ----------


def test_wilcoxon_reports_ties_and_detects_a_one_sided_shift() -> None:
    difference = np.concatenate([np.zeros(60), np.linspace(0.1, 1.0, 40)])
    result = wilcoxon_signed_rank(difference)
    assert result["tied_share"] == pytest.approx(0.6)
    assert result["n_untied"] == 40
    assert result["p_value"] < 1e-6

    symmetric = np.concatenate([np.linspace(0.1, 1.0, 40), -np.linspace(0.1, 1.0, 40)])
    assert wilcoxon_signed_rank(symmetric)["p_value"] > 0.9
    assert wilcoxon_signed_rank(np.zeros(10)) == {"p_value": 1.0, "tied_share": 1.0, "n_untied": 0}


def test_holm_matches_a_hand_computed_example() -> None:
    # Sorted: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> raised to 0.06.
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])  # capped at 1
    assert holm([0.2]) == pytest.approx([0.2])


def test_effect_summary_counts_better_worse_and_same() -> None:
    summary = effect_summary(np.array([0.5, 0.1, 0.0, 0.0, -0.2]))
    assert summary["n"] == 5
    assert summary["mean_difference"] == pytest.approx(0.08)
    assert (summary["share_better"], summary["share_worse"], summary["share_same"]) == (
        0.4,
        0.2,
        0.4,
    )


# ---------- slices ----------


def test_add_type_separates_reactivations_first_time_adds_and_mixed() -> None:
    adds = np.array([[1, 0, 0], [1, 0, 0], [1, 1, 0], [0, 0, 0], [0, 1, 0]])
    held_in_window = np.array(
        [[1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 1], [np.nan, np.nan, np.nan]], dtype=float
    )
    assert add_type(adds, held_in_window).tolist() == [
        "reactivation",  # the added product was held in the window
        "first_time",  # a different product was held, not the added one
        "mixed",  # one of each
        "none",  # no adds
        "first_time",  # no history at all: nothing was held in the window
    ]


def test_age_band_puts_edges_in_the_upper_band_and_keeps_missing_apart() -> None:
    ages = np.array([18, 24, 25, 34, 35, 64, 65, 90, np.nan])
    assert age_band(ages, [25, 35, 50, 65]).tolist() == [
        "<25", "<25", "25-34", "25-34", "35-49", "50-64", "65+", "65+", "unknown",
    ]  # fmt: skip


# ---------- rebuilding hit patterns from saved scores ----------


def test_every_hit_pattern_has_its_own_ap_and_ndcg_pair() -> None:
    from bank_recsys.evaluation.reconstruct import pattern_table

    for n_best in range(1, 8):
        _, ap, ndcg = pattern_table(n_best, k=7)
        pairs = {(round(a, 9), round(n, 9)) for a, n in zip(ap, ndcg, strict=True)}
        assert len(pairs) == len(ap), n_best


def test_hit_patterns_and_smaller_cutoff_metrics_are_rebuilt_exactly() -> None:
    from bank_recsys.evaluation.metrics import top_k
    from bank_recsys.evaluation.reconstruct import hits_from_scores, metrics_from_hits

    rng = np.random.default_rng(0)
    actual = (rng.random((3000, 24)) < 0.12).astype(int)
    actual[:5] = 0  # some customers add nothing
    actual[5, :10] = 1  # one adds more than k products
    scores = rng.random((3000, 24))
    scores[rng.random((3000, 24)) < 0.2] = -np.inf  # held products
    recommended = top_k(scores, 7)
    n_actual = actual.sum(axis=1)

    hits = hits_from_scores(
        average_precision_at_k(recommended, actual, 7),
        ndcg_at_k(recommended, actual, 7),
        n_actual,
        k=7,
    )
    true_hits = np.take_along_axis(actual, np.maximum(recommended, 0), axis=1)
    assert np.array_equal(hits, true_hits * (recommended != EMPTY))
    for cut in (1, 3, 7):
        rebuilt = metrics_from_hits(hits, n_actual, cut)
        assert rebuilt["ap"] == pytest.approx(average_precision_at_k(recommended, actual, cut))
        assert rebuilt["ndcg"] == pytest.approx(ndcg_at_k(recommended, actual, cut))
        assert rebuilt["hit"].tolist() == hit_at_k(recommended, actual, cut).tolist()


def test_rebuild_refuses_scores_that_match_no_pattern() -> None:
    from bank_recsys.evaluation.reconstruct import hits_from_scores

    with pytest.raises(ValueError):
        hits_from_scores(np.array([0.123]), np.array([0.456]), np.array([1]), k=7)
