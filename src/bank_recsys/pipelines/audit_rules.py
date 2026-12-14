"""Read-only audit: how often the frozen model's top N breaks the eligibility rules.

Run with:  python -m bank_recsys.pipelines.audit_rules   (after build_serving)

Every customer in the serving table is scored with the frozen model, once
without the rules and once with them, and rule breaks are counted in both.
"""

import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from bank_recsys.api.rules import apply_rules
from bank_recsys.config import load_config
from bank_recsys.data.schema import PRODUCT_COLS
from bank_recsys.evaluation.metrics import EMPTY, top_k
from bank_recsys.models.baselines import mask_held
from bank_recsys.models.gbm import feature_matrix, gbm_scores


def count_breaks(top: np.ndarray, age: np.ndarray, rules: dict) -> dict[str, int]:
    """Rule breaks in a (customers, n) matrix of recommended product indices."""
    index = {product: i for i, product in enumerate(PRODUCT_COLS)}

    def offered(products: list[str]) -> np.ndarray:
        return np.isin(top, [index[p] for p in products])

    unknown = np.isnan(age)[:, None]
    adult = (np.nan_to_num(age, nan=-1.0) >= rules["adult_age"])[:, None]
    minor = ~adult & ~unknown
    restricted = offered(rules["minors_only"]) | offered(rules["adults_only"])
    pairs = sum(int((offered(group).sum(axis=1) > 1).sum()) for group in rules.get("one_of", []))
    return {
        "minors_only_product_to_adult": int((offered(rules["minors_only"]) & adult).sum()),
        "adults_only_product_to_minor": int((offered(rules["adults_only"]) & minor).sum()),
        "age_restricted_product_with_no_age": int((restricted & unknown).sum()),
        "customers_with_two_products_of_a_one_of_group": pairs,
    }


def main() -> None:
    cfg = load_config()
    api = cfg["api"]
    model_file = Path(api["model_file"])
    sha256 = hashlib.sha256(model_file.read_bytes()).hexdigest()
    frozen = json.loads(Path(api["frozen_hashes_file"]).read_text())["model_sha256"]
    if sha256 != frozen[model_file.name]:
        raise SystemExit(f"{model_file} is not the frozen model.")

    table = pl.read_parquet(api["features_file"])
    age = table["age"].cast(pl.Float64).to_numpy()
    held = table.select(PRODUCT_COLS).to_numpy()
    features = feature_matrix(table, PRODUCT_COLS, cfg["features"]["history_window"])
    scores = mask_held(gbm_scores(lgb.Booster(model_file=model_file), features), held)

    before = top_k(scores, api["top_n"])
    after = top_k(apply_rules(scores, age, api["rules"]), api["top_n"])
    changed = (before != after).any(axis=1)
    results = {
        "features_month": api["serving_month"],
        "model_sha256": sha256,
        "top_n": api["top_n"],
        "customers": table.height,
        "recommendations": int((before != EMPTY).sum()),
        "rules": api["rules"],
        "breaks_without_rules": count_breaks(before, age, api["rules"]),
        "breaks_with_rules": count_breaks(after, age, api["rules"]),
        "customers_whose_top_n_changed": int(changed.sum()),
        "recommendations_with_rules": int((after != EMPTY).sum()),
    }
    Path(api["rule_audit_file"]).write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
