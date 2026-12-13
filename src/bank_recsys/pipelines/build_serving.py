"""Build the feature table the API serves from: one row per customer for the latest month.

Run with:  python -m bank_recsys.pipelines.build_serving

The same feature code as training is used (features.add_history), with month t
set to the serving month. That month has no label, because the month after it
is not in the data.
"""

from pathlib import Path

import polars as pl

from bank_recsys.config import load_config
from bank_recsys.data.schema import PRODUCT_COLS
from bank_recsys.features import add_history
from bank_recsys.models.gbm import feature_names
from bank_recsys.split import parse_month


def main() -> None:
    cfg = load_config()
    api_cfg = cfg["api"]
    window = cfg["features"]["history_window"]
    month_t = parse_month(api_cfg["serving_month"])

    clean = pl.scan_parquet(cfg["data"]["clean_file"])
    table = (
        add_history(clean, clean, month_t, PRODUCT_COLS, window)
        .select("customer_id", *feature_names(PRODUCT_COLS, window))
        .sort("customer_id")
        .collect()
    )
    if table.height == 0:
        raise SystemExit(f"No rows for {api_cfg['serving_month']} in the clean data.")
    if table["customer_id"].n_unique() != table.height:
        raise SystemExit("A customer has more than one row in the serving month.")

    out = Path(api_cfg["features_file"])
    out.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(out)
    print(f"{table.height:,} customers, {table.width - 1} features -> {out}")


if __name__ == "__main__":
    main()
