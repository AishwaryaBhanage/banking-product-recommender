"""Customer groups for the descriptive slices. No model is involved here."""

from collections.abc import Sequence

import numpy as np

NONE, REACTIVATION, FIRST_TIME, MIXED = "none", "reactivation", "first_time", "mixed"


def add_type(adds: np.ndarray, held_in_window: np.ndarray) -> np.ndarray:
    """Classify each customer by the kind of products they add.

    A re-activation add is a product added in t+1 that the customer held in at
    least one of the window months before t. Anything else is a first-time add
    (first time within the window; older history is not looked at).

    adds:            (customers, products) 1 where the product is added.
    held_in_window:  (customers, products) 1 where it was held in the window; NaN counts as 0.
    Returns "none", "reactivation" (all adds are), "first_time" (none are) or "mixed".
    """
    added = adds.astype(bool)
    lapsed = np.nan_to_num(held_in_window.astype(float)) > 0
    n_adds = added.sum(axis=1)
    n_reactivated = (added & lapsed).sum(axis=1)
    kind = np.full(len(adds), MIXED, dtype=object)
    kind[n_reactivated == n_adds] = REACTIVATION
    kind[n_reactivated == 0] = FIRST_TIME
    kind[n_adds == 0] = NONE
    return kind.astype(str)


def age_band_labels(edges: Sequence[int]) -> list[str]:
    """Band names in order, e.g. edges [25, 35] -> "<25", "25-34", "35+", then "unknown"."""
    middle = [f"{low}-{high - 1}" for low, high in zip(edges[:-1], edges[1:], strict=True)]
    return [f"<{edges[0]}", *middle, f"{edges[-1]}+", "unknown"]


def age_band(age: np.ndarray, edges: Sequence[int]) -> np.ndarray:
    """Label each age by its band. A missing age (NaN) is "unknown"."""
    age = age.astype(float)
    index = np.where(np.isnan(age), len(edges) + 1, np.digitize(np.nan_to_num(age), edges))
    return np.array(age_band_labels(edges))[index]
