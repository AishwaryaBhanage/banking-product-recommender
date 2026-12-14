"""Eligibility rules applied after scoring, before the top products are picked.

The frozen model is not changed. A blocked product gets a score of -inf, the
same way a held product does, so the next-best product takes its place.

Rules (products and the age limit come from the config):
- adults_only   never offered when the customer is under the adult age
- minors_only   never offered when the customer is at or over the adult age
- one_of        at most one product of each group; the highest-scoring one is kept
A customer with no recorded age is offered neither adults-only nor minors-only products.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np

from bank_recsys.data.schema import PRODUCT_COLS


def apply_rules(
    scores: np.ndarray,
    age: np.ndarray,
    rules: dict[str, Any],
    product_cols: Sequence[str] = PRODUCT_COLS,
) -> np.ndarray:
    """Copy of `scores` with ineligible products set to -inf.

    scores: (customers, products), held products already -inf.
    age:    (customers,) with NaN where the age is not recorded.
    """
    scores = scores.copy()
    index = {product: i for i, product in enumerate(product_cols)}
    unknown = np.isnan(age)
    is_adult = np.nan_to_num(age, nan=-1.0) >= rules["adult_age"]

    for product in rules.get("adults_only", []):
        scores[unknown | ~is_adult, index[product]] = -np.inf
    for product in rules.get("minors_only", []):
        scores[unknown | is_adult, index[product]] = -np.inf
    for group in rules.get("one_of", []):
        columns = [index[product] for product in group]
        best = scores[:, columns].argmax(axis=1)  # ties keep the first product listed
        for position, column in enumerate(columns):
            scores[best != position, column] = -np.inf
    return scores
