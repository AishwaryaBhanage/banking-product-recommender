"""Read-only audit of the business-rule filter with the frozen model.

Run with:  python -m bank_recsys.pipelines.audit_rules   (after build_serving)

1. Serving month: every customer is scored once without the rules and once with
   them, and rule breaks in the top N are counted in both.
2. VALIDATION month only: MAP@k and NDCG@k of adders with and without the
   filter. The test month is never read here.
"""

import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from bank_recsys.api.rules import NOT_BLOCKED, RULE_NAMES, apply_rules, blocked_by
from bank_recsys.config import load_config
from bank_recsys.data.schema import PRODUCT_COLS
from bank_recsys.evaluation.metrics import EMPTY, average_precision_at_k, ndcg_at_k, top_k
from bank_recsys.labels import add_col
from bank_recsys.models.baselines import mask_held
from bank_recsys.models.gbm import feature_matrix, gbm_scores
from bank_recsys.split import VALIDATION


def count_breaks(top: np.ndarray, blocked: np.ndarray) -> dict[str, int]:
    """Recommendations in a (customers, n) top-N matrix that each rule forbids."""
    rule_of_pick = np.take_along_axis(blocked, np.maximum(top, 0), axis=1)
    rule_of_pick = np.where(top == EMPTY, NOT_BLOCKED, rule_of_pick)
    return {name: int((rule_of_pick == i).sum()) for i, name in enumerate(RULE_NAMES)}


def main() -> None:
    cfg = load_config()
    api = cfg["api"]
    k = cfg["evaluation"]["top_k"]
    window = cfg["features"]["history_window"]
    model_file = Path(api["model_file"])
    sha256 = hashlib.sha256(model_file.read_bytes()).hexdigest()
    frozen = json.loads(Path(api["frozen_hashes_file"]).read_text())["model_sha256"]
    if sha256 != frozen[model_file.name]:
        raise SystemExit(f"{model_file} is not the frozen model.")
    booster = lgb.Booster(model_file=model_file)

    def scored(table: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        held = table.select(PRODUCT_COLS).to_numpy()
        scores = mask_held(gbm_scores(booster, feature_matrix(table, PRODUCT_COLS, window)), held)
        return scores, table["age"].cast(pl.Float64).to_numpy()

    # 1. Serving month: rule breaks in the top N.
    serving = pl.read_parquet(api["features_file"])
    scores, age = scored(serving)
    blocked = blocked_by(age, api["rules"])
    before = top_k(scores, api["top_n"])
    after = top_k(apply_rules(scores, age, api["rules"]), api["top_n"])

    # 2. Validation adders: effect of the filter on the ranking metrics.
    dataset = pl.scan_parquet(Path(cfg["features"]["dataset_dir"]) / "*.parquet")
    valid = dataset.filter((pl.col("split") == VALIDATION) & (pl.col("n_adds") > 0)).collect()
    actual = valid.select([add_col(p) for p in PRODUCT_COLS]).to_numpy()
    valid_scores, valid_age = scored(valid)
    valid_blocked = blocked_by(valid_age, api["rules"]) != NOT_BLOCKED
    ranked = {
        "unfiltered": top_k(valid_scores, k),
        "filtered": top_k(apply_rules(valid_scores, valid_age, api["rules"]), k),
    }
    ap = {name: average_precision_at_k(top, actual, k) for name, top in ranked.items()}
    ndcg = {name: ndcg_at_k(top, actual, k) for name, top in ranked.items()}
    difference = ap["filtered"] - ap["unfiltered"]

    results = {
        "model_sha256": sha256,
        "rules": api["rules"],
        "serving_month": {
            "month": api["serving_month"],
            "top_n": api["top_n"],
            "customers": serving.height,
            "recommendations": int((before != EMPTY).sum()),
            "breaks_without_filter": count_breaks(before, blocked),
            "breaks_with_filter": count_breaks(after, blocked),
            "customers_whose_top_n_changed": int((before != after).any(axis=1).sum()),
            "recommendations_with_filter": int((after != EMPTY).sum()),
        },
        "validation_adders": {
            "adders": valid.height,
            f"map@{k}_unfiltered": round(float(ap["unfiltered"].mean()), 5),
            f"map@{k}_filtered": round(float(ap["filtered"].mean()), 5),
            f"map@{k}_difference": round(float(difference.mean()), 6),
            f"ndcg@{k}_unfiltered": round(float(ndcg["unfiltered"].mean()), 5),
            f"ndcg@{k}_filtered": round(float(ndcg["filtered"].mean()), 5),
            "adders_better": int((difference > 1e-12).sum()),
            "adders_worse": int((difference < -1e-12).sum()),
            "real_adds_of_a_blocked_product": int((actual.astype(bool) & valid_blocked).sum()),
        },
    }
    Path(api["rule_audit_file"]).write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
