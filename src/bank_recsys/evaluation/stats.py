"""Paired statistics on per-customer metric differences.

Two models are always compared on the same customers, so every function takes
the per-customer difference d = metric(model A) - metric(model B).
"""

from collections.abc import Sequence

import numpy as np
from scipy import stats as scipy_stats

SAME = 1e-12  # differences smaller than this are floating-point noise, counted as ties


def paired_bootstrap_ci(
    difference: np.ndarray,
    n_resamples: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
    chunk: int = 200,
) -> tuple[float, float]:
    """Percentile confidence interval for the mean paired difference.

    Customers are resampled with replacement; each resample keeps a customer's
    two scores together (that is the pairing) and recomputes the mean difference.
    """
    rng = np.random.default_rng(seed)
    n = len(difference)
    means = np.empty(n_resamples)
    for start in range(0, n_resamples, chunk):
        size = min(chunk, n_resamples - start)
        picked = rng.integers(0, n, size=(size, n))
        means[start : start + size] = difference[picked].mean(axis=1)
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def wilcoxon_signed_rank(difference: np.ndarray) -> dict[str, float | int]:
    """Two-sided Wilcoxon signed-rank test, with the share of tied pairs.

    Tied pairs (difference of zero) carry no information about direction and
    are dropped, which is the standard method. Their share is reported because
    the test then speaks only for the customers the two models rank differently.
    """
    untied = difference[np.abs(difference) > SAME]
    tied_share = 1 - len(untied) / len(difference)
    if len(untied) == 0:
        return {"p_value": 1.0, "tied_share": tied_share, "n_untied": 0}
    result = scipy_stats.wilcoxon(untied, alternative="two-sided", method="approx")
    return {"p_value": float(result.pvalue), "tied_share": tied_share, "n_untied": len(untied)}


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in the input order.

    The smallest p is multiplied by m, the next by m-1, and so on; adjusted
    values are never allowed to go down along that order, and are capped at 1.
    """
    m = len(p_values)
    order = np.argsort(p_values, kind="stable")
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, index in enumerate(order):
        running_max = max(running_max, (m - rank) * p_values[index])
        adjusted[index] = min(1.0, running_max)
    return adjusted.tolist()


def effect_summary(difference: np.ndarray) -> dict[str, float | int]:
    """Effect size in plain terms: the mean difference and who it helps or hurts."""
    n = len(difference)
    better = int((difference > SAME).sum())
    worse = int((difference < -SAME).sum())
    return {
        "n": n,
        "mean_difference": float(difference.mean()),
        "share_better": better / n,
        "share_worse": worse / n,
        "share_same": (n - better - worse) / n,
    }
