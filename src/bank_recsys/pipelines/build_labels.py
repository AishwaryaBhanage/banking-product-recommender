"""Stage 2: clean Parquet -> "add" labels Parquet and a label summary.

Run with:  python -m bank_recsys.pipelines.build_labels
"""

import json
from pathlib import Path

import polars as pl

from bank_recsys.config import load_config
from bank_recsys.labels import build_labels, reactivation_summary, summarise_labels


def main() -> None:
    cfg = load_config()
    clean_file = Path(cfg["data"]["clean_file"])
    labels_file = Path(cfg["labels"]["labels_file"])
    summary_file = Path(cfg["labels"]["summary_file"])

    if not clean_file.exists():
        raise FileNotFoundError(f"{clean_file} not found. Run the prepare_data stage first.")
    for f in (labels_file, summary_file):
        f.parent.mkdir(parents=True, exist_ok=True)

    build_labels(pl.scan_parquet(clean_file)).sink_parquet(labels_file)

    labels = pl.scan_parquet(labels_file)
    summary = summarise_labels(labels)
    # Re-activations are measured on the last labelled month, which is the test month.
    last_month_t = labels.select(pl.col("date").max()).collect().item()
    summary["last_month_reactivations"] = reactivation_summary(
        pl.scan_parquet(clean_file), labels, last_month_t
    )
    summary_file.write_text(json.dumps(summary, indent=2))
    print(f"pairs: {summary['pairs']:,}  adds: {summary['adds']:,}")
    print(f"share of pairs with no add: {summary['share_pairs_with_no_add']:.4f}")
    re = summary["last_month_reactivations"]
    print(f"re-activation share in {re['month_t']}: {re['reactivation_share']:.4f}")
    for month in summary["per_month"]:
        print(f"{month['month_t']} -> {month['label_month']}: {month['pairs']:,} pairs")


if __name__ == "__main__":
    main()
