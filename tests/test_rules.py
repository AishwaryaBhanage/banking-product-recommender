"""Unit tests for the business-rule filter. No database needed."""

import numpy as np

from bank_recsys.api.rules import (
    ADULTS_ONLY_FOR_MINOR,
    AGE_UNKNOWN,
    MINORS_ONLY_FOR_ADULT,
    NOT_BLOCKED,
    RULE_NAMES,
    apply_rules,
    blocked_by,
)
from bank_recsys.evaluation.metrics import top_k

PRODUCTS = ["junior", "card", "loan", "mortgage", "payroll", "other"]
RULES = {"adult_age": 18, "minors_only": ["junior"], "adults_only": ["card", "loan", "mortgage"]}
NAN = np.nan


def rules_hit(age: float) -> dict[str, str]:
    """product -> name of the rule blocking it, for one customer of this age."""
    row = blocked_by(np.array([age]), RULES, PRODUCTS)[0]
    return {p: RULE_NAMES[r] for p, r in zip(PRODUCTS, row, strict=True) if r != NOT_BLOCKED}


def test_rule_1_minors_only_product_is_blocked_for_adults() -> None:
    assert rules_hit(18) == {"junior": MINORS_ONLY_FOR_ADULT}  # 18 counts as adult
    assert rules_hit(19) == {"junior": MINORS_ONLY_FOR_ADULT}
    assert rules_hit(70) == {"junior": MINORS_ONLY_FOR_ADULT}
    assert "junior" not in rules_hit(17)


def test_rule_2_adults_only_products_are_blocked_for_minors() -> None:
    expected = dict.fromkeys(["card", "loan", "mortgage"], ADULTS_ONLY_FOR_MINOR)
    assert rules_hit(17) == expected
    assert rules_hit(0) == expected
    assert not {"card", "loan", "mortgage"} & set(rules_hit(18))


def test_rule_4_every_age_restricted_product_is_blocked_when_age_is_unknown() -> None:
    assert rules_hit(NAN) == dict.fromkeys(["junior", "card", "loan", "mortgage"], AGE_UNKNOWN)


def test_unrestricted_products_are_never_blocked() -> None:
    for age in (5.0, 17.0, 18.0, 60.0, NAN):
        assert not {"payroll", "other"} & set(rules_hit(age))


def test_the_list_is_refilled_from_the_next_best_products() -> None:
    #                  junior card  loan  mortg payroll other
    scores = np.array([[0.90, 0.50, 0.40, 0.30, 0.20, 0.10]] * 3)
    scores[:, 3] = -np.inf  # mortgage is already held
    filtered = apply_rules(scores, np.array([30.0, 12.0, NAN]), RULES, PRODUCTS)
    top = [[PRODUCTS[i] for i in row if i >= 0] for row in top_k(filtered, 3)]
    assert top[0] == ["card", "loan", "payroll"]  # adult: junior removed, payroll moves up
    assert top[1] == ["junior", "payroll", "other"]  # minor: card and loan removed
    assert top[2] == ["payroll", "other"]  # no age: only two eligible products are left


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
