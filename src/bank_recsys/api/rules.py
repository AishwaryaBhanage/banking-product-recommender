"""Business-rule filter applied after scoring, before the top products are picked.

The frozen model is not changed. A blocked product gets a score of -inf, the
same way a held product does, so the list is refilled from the next-best products.

Rules (the products and the age limit come from the config):
- minors_only_product_for_adult        a minors-only product, customer at or over the adult age
- adults_only_product_for_minor        an adults-only product, customer under the adult age
- age_restricted_product_age_unknown   either kind of product, customer's age not recorded
"""

from collections.abc import Sequence
from typing import Any

import numpy as np

from bank_recsys.data.schema import PRODUCT_COLS

MINORS_ONLY_FOR_ADULT = "minors_only_product_for_adult"
ADULTS_ONLY_FOR_MINOR = "adults_only_product_for_minor"
AGE_UNKNOWN = "age_restricted_product_age_unknown"
RULE_NAMES = [MINORS_ONLY_FOR_ADULT, ADULTS_ONLY_FOR_MINOR, AGE_UNKNOWN]
NOT_BLOCKED = -1


def blocked_by(
    age: np.ndarray, rules: dict[str, Any], product_cols: Sequence[str] = PRODUCT_COLS
) -> np.ndarray:
    """(customers, products) index into RULE_NAMES of the rule blocking each product, or -1.

    age: (customers,) with NaN where the age is not recorded.
    """
    index = {product: i for i, product in enumerate(product_cols)}
    blocked = np.full((len(age), len(product_cols)), NOT_BLOCKED, dtype=np.int8)
    unknown = np.isnan(age)
    is_adult = ~unknown & (np.nan_to_num(age) >= rules["adult_age"])
    is_minor = ~unknown & ~is_adult
    for product in rules.get("minors_only", []):
        blocked[is_adult, index[product]] = RULE_NAMES.index(MINORS_ONLY_FOR_ADULT)
        blocked[unknown, index[product]] = RULE_NAMES.index(AGE_UNKNOWN)
    for product in rules.get("adults_only", []):
        blocked[is_minor, index[product]] = RULE_NAMES.index(ADULTS_ONLY_FOR_MINOR)
        blocked[unknown, index[product]] = RULE_NAMES.index(AGE_UNKNOWN)
    return blocked


def apply_rules(
    scores: np.ndarray,
    age: np.ndarray,
    rules: dict[str, Any],
    product_cols: Sequence[str] = PRODUCT_COLS,
) -> np.ndarray:
    """Copy of `scores` with every blocked product set to -inf. Other scores are untouched."""
    return np.where(blocked_by(age, rules, product_cols) == NOT_BLOCKED, scores, -np.inf)
