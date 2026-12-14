"""Plain-word reasons for a recommendation, from SHAP values.

LightGBM computes exact TreeSHAP contributions itself (pred_contrib=True): for
each product, how much each feature pushed that product's raw score up or down
for this customer. The reasons are the features that pushed it up the most.

They explain the model's score. They are not causes of customer behaviour.
"""

from collections.abc import Sequence

import lightgbm as lgb
import numpy as np

from bank_recsys.data.schema import FEATURE_COLS, PRODUCT_COLS, PRODUCT_NAMES
from bank_recsys.features import any_col, lag1_col
from bank_recsys.models.gbm import SEGMENT_CODES

# Demographic features are shown to staff only, never as a reason given to a customer.
INTERNAL_FEATURES = frozenset([*FEATURE_COLS, "income_missing"])
CUSTOMER, INTERNAL = "customer", "internal"

SEGMENT_WORDS = {0: "top segment", 1: "individuals segment", 2: "university segment"}
assert set(SEGMENT_WORDS) == set(SEGMENT_CODES.values())


def contributions(booster: lgb.Booster, features: np.ndarray) -> np.ndarray:
    """(products, features + 1) SHAP values for one customer; the last column is the baseline.

    Each row sums to that product's raw score (before the softmax).
    """
    flat = booster.predict(features, pred_contrib=True, num_iteration=booster.best_iteration)
    return np.asarray(flat).reshape(-1, features.shape[1] + 1)


def _templates(window: int) -> dict[str, tuple[str, str, str]]:
    """feature -> wording when the value is 1, 0 and missing, for the yes/no features."""
    words: dict[str, tuple[str, str, str]] = {
        "is_active": ("active customer", "inactive customer", "activity not recorded"),
        "joined_recently": (
            "joined in the last 6 months",
            "customer for more than 6 months",
            "joining date not recorded",
        ),
        "income_missing": ("income not recorded", "income is recorded", "income not recorded"),
    }
    for product in PRODUCT_COLS:
        name = PRODUCT_NAMES[product].lower()
        words[product] = (f"currently holds {name}", f"does not hold {name}", "")
        words[lag1_col(product)] = (
            f"held {name} last month",
            f"did not hold {name} last month",
            "no record for last month",
        )
        words[any_col(product, window)] = (
            f"held {name} in the last {window} months",
            f"has not held {name} in the last {window} months",
            f"no record in the last {window} months",
        )
    return words


def describe(feature: str, value: float, window: int = 5) -> str:
    """One feature and its value for this customer, in plain words. NaN means missing."""
    missing = bool(np.isnan(value))
    if feature == "age":
        return "age not recorded" if missing else f"age {value:.0f}"
    if feature == "tenure_months":
        return "tenure not recorded" if missing else f"customer for {value:.0f} months"
    if feature == "income":
        # The amount is never put into words: raw income values are not exposed.
        return "income not recorded" if missing else "household income"
    if feature == "segment":
        return "segment not recorded" if missing else SEGMENT_WORDS[int(value)]
    if feature == "history_months":
        return f"{value:.0f} of the last {window} months on record"
    yes, no, unknown = _templates(window)[feature]
    return unknown if missing else (yes if value == 1 else no)


def top_reasons(
    contribution: np.ndarray,
    names: Sequence[str],
    values: np.ndarray,
    product: str,
    group: str,
    n: int = 3,
    window: int = 5,
) -> list[dict[str, str | float]]:
    """The n features of one group that raised this product's score the most, best first.

    group: CUSTOMER keeps holdings and history features (what could be told to
    the customer); INTERNAL keeps demographics (age, tenure, income, segment,
    activity), for staff only.

    contribution: (features,) SHAP values for this product (baseline column removed).
    The product's own "does not hold it" flag is skipped: every recommended
    product is one the customer does not hold, so it explains nothing.
    Features that lowered the score are never listed.
    """
    reasons = []
    for index in np.argsort(-contribution, kind="stable"):
        if contribution[index] <= 0 or len(reasons) == n:
            break
        if names[index] == product or (names[index] in INTERNAL_FEATURES) != (group == INTERNAL):
            continue
        reasons.append(
            {
                "feature": names[index],
                "text": describe(names[index], float(values[index]), window),
                "contribution": round(float(contribution[index]), 4),
            }
        )
    return reasons
