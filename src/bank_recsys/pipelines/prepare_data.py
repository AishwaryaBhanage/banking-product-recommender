"""Stage 1: raw CSV -> clean Parquet, a customer-level dev sample, and a data profile.

Run with:  python -m bank_recsys.pipelines.prepare_data
"""

import json
from pathlib import Path

import polars as pl

from bank_recsys.config import load_config
from bank_recsys.data.load import clean, profile, sample_customers, scan_raw


def main() -> None:
    cfg = load_config()
    data_cfg = cfg["data"]
    raw_file = Path(data_cfg["raw_file"])
    clean_file = Path(data_cfg["clean_file"])
    sample_file = Path(data_cfg["sample_file"])
    profile_file = Path(data_cfg["profile_file"])

    if not raw_file.exists():
        raise FileNotFoundError(f"{raw_file} not found. Run scripts/download_data.sh first.")
    for f in (clean_file, sample_file, profile_file):
        f.parent.mkdir(parents=True, exist_ok=True)

    clean(scan_raw(raw_file), age_max=data_cfg["age_max"]).sink_parquet(clean_file)

    cleaned = pl.scan_parquet(clean_file)
    sample_customers(cleaned, data_cfg["sample_fraction"], cfg["seed"]).sink_parquet(sample_file)

    report = profile(cleaned)
    profile_file.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
