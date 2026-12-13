"""Stage 3: labels + history features + split name -> one Parquet file per month t.

Run with:  python -m bank_recsys.pipelines.build_dataset
"""

import json
from pathlib import Path

import polars as pl

from bank_recsys.config import load_config
from bank_recsys.data.schema import PRODUCT_COLS
from bank_recsys.features import add_history, model_feature_sources, month_number
from bank_recsys.labels import add_col
from bank_recsys.split import split_expr, split_from_config


def main() -> None:
    cfg = load_config()
    window = cfg["features"]["history_window"]
    dataset_dir = Path(cfg["features"]["dataset_dir"])
    summary_file = Path(cfg["features"]["summary_file"])
    split = split_from_config(cfg)

    clean = pl.scan_parquet(cfg["data"]["clean_file"])
    labels = pl.scan_parquet(cfg["labels"]["labels_file"])

    # Every kept month needs a full window of earlier months in the data.
    first_data_month = clean.select(pl.col("date").min()).collect().item()
    if month_number(split.train_first) - window < month_number(first_data_month):
        raise ValueError(
            f"train_first {split.train_first} leaves no full {window}-month window: "
            f"data starts {first_data_month}"
        )

    dataset_dir.mkdir(parents=True, exist_ok=True)
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    for old_file in dataset_dir.glob("*.parquet"):
        old_file.unlink()

    add_cols = [add_col(p) for p in PRODUCT_COLS]
    per_month = []
    for month_t in split.all_months:
        frame = (
            add_history(labels, clean, month_t, PRODUCT_COLS, window)
            .with_columns(split_expr(split), pl.sum_horizontal(add_cols).alias("n_adds"))
            .collect()
        )
        frame.write_parquet(dataset_dir / f"{month_t:%Y-%m}.parquet")
        per_month.append(
            {
                "month_t": f"{month_t:%Y-%m}",
                "split": split.name_for(month_t),
                "rows": frame.height,
                "adders": int((frame["n_adds"] > 0).sum()),
                "adds": int(frame["n_adds"].sum()),
                "rows_with_full_history": int((frame["history_months"] == window).sum()),
                "rows_with_no_history": int((frame["history_months"] == 0).sum()),
            }
        )
        print(per_month[-1])

    per_split = {}
    for name in ("train", "validation", "test"):
        months = [m for m in per_month if m["split"] == name]
        per_split[name] = {
            "months": [m["month_t"] for m in months],
            "rows": sum(m["rows"] for m in months),
            "adders": sum(m["adders"] for m in months),
            "adds": sum(m["adds"] for m in months),
        }

    features = model_feature_sources(PRODUCT_COLS, window)
    summary = {
        "history_window": window,
        "per_split": per_split,
        "per_month": per_month,
        "n_model_features": len(features),
        "model_features": features,
    }
    summary_file.write_text(json.dumps(summary, indent=2))
    print(json.dumps(per_split, indent=2))


if __name__ == "__main__":
    main()
