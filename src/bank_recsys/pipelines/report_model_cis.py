"""Per-model MAP@k with a 95% bootstrap interval, from the SAVED per-customer test scores.

Run with:  python -m bank_recsys.pipelines.report_model_cis

No model is run and the test month is not re-scored. These intervals were added
after the freeze for the report page; they are descriptive. The pre-registered
tests are the paired differences in stats_results.json.
"""

import json
from pathlib import Path

import polars as pl

from bank_recsys.config import load_config
from bank_recsys.evaluation.stats import paired_bootstrap_ci
from bank_recsys.models.predict import MODEL_NAMES
from bank_recsys.split import TEST


def main() -> None:
    cfg = load_config()
    stats_cfg = cfg["stats"]
    k = cfg["evaluation"]["top_k"]
    scores = pl.read_parquet(Path(cfg["evaluation"]["per_customer_dir"]) / f"{TEST}.parquet")
    adders = scores.filter(pl.col("is_adder"))
    results = {
        "split": TEST,
        "set": "adders",
        "adders": adders.height,
        "note": "descriptive; added after the freeze; computed from saved per-customer scores",
        "n_resamples": stats_cfg["n_resamples"],
        "seed": cfg["seed"],
        "models": {},
    }
    for model in MODEL_NAMES:
        ap = adders[f"ap_{model}"].to_numpy()
        low, high = paired_bootstrap_ci(
            ap, stats_cfg["n_resamples"], cfg["seed"], stats_cfg["alpha"]
        )
        results["models"][model] = {
            f"map@{k}": round(float(ap.mean()), 5),
            "ci95": [round(low, 5), round(high, 5)],
        }
    Path(stats_cfg["model_cis_file"]).write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
