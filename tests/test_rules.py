"""Unit tests for the eligibility rules. No database needed."""

import numpy as np

from bank_recsys.api.rules import apply_rules

PRODUCTS = ["junior", "card", "loan", "payroll", "pension_payroll", "other"]
RULES = {
    "adult_age": 18,
    "adults_only": ["card", "loan"],
    "minors_only": ["junior"],
    "one_of": [["payroll", "pension_payroll"]],
}
NAN, INF = np.nan, np.inf


def blocked(scores: np.ndarray, age: list[float]) -> list[list[str]]:
    out = apply_rules(scores, np.array(age), RULES, PRODUCTS)
    return [[p for p, s in zip(PRODUCTS, row, strict=True) if np.isneginf(s)] for row in out]


def test_age_rules_block_by_age_and_block_both_ways_when_age_is_missing() -> None:
    scores = np.tile([0.3, 0.2, 0.1, 0.25, 0.05, 0.1], (4, 1))
    result = blocked(scores, [17, 18, 40, NAN])
    assert result[0] == ["card", "loan", "pension_payroll"]  # a minor
    assert result[1] == ["junior", "pension_payroll"]  # 18 counts as adult
    assert result[2] == ["junior", "pension_payroll"]
    assert result[3] == ["junior", "card", "loan", "pension_payroll"]  # age not recorded


def test_one_of_keeps_the_higher_score_and_respects_held_products() -> None:
    scores = np.array(
        [
            [0.0, 0.0, 0.0, 0.2, 0.6, 0.1],  # pension payroll scores higher: payroll is blocked
            [0.0, 0.0, 0.0, -INF, 0.6, 0.1],  # payroll already held: pension payroll stays
            [0.0, 0.0, 0.0, 0.4, 0.4, 0.1],  # a tie keeps the first product listed
        ]
    )
    out = apply_rules(scores, np.array([40.0, 40.0, 40.0]), RULES, PRODUCTS)
    assert np.isneginf(out[0, 3]) and out[0, 4] == 0.6
    assert np.isneginf(out[1, 3]) and out[1, 4] == 0.6
    assert out[2, 3] == 0.4 and np.isneginf(out[2, 4])


def test_rules_never_change_a_surviving_score_or_the_input() -> None:
    scores = np.random.default_rng(0).random((50, 6))
    original = scores.copy()
    out = apply_rules(scores, np.full(50, 30.0), RULES, PRODUCTS)
    assert np.array_equal(scores, original)
    kept = ~np.isneginf(out)
    assert np.array_equal(out[kept], original[kept])
    assert np.array_equal(
        apply_rules(scores, np.full(50, 30.0), {"adult_age": 18}, PRODUCTS), scores
    )
