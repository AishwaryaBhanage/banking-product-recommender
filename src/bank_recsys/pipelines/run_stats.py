"""Paired hypothesis tests and descriptive slices on saved per-customer scores.

Run with:  python -m bank_recsys.pipelines.run_stats                 (test month)
           python -m bank_recsys.pipelines.run_stats --split validation

Reads the per-customer file written by `evaluate`; no model is run here. The
comparisons, the resample count and the age bands come from the config and were
committed before the test month was scored.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from bank_recsys.config import load_config
from bank_recsys.evaluation.plots import forest_plot
from bank_recsys.evaluation.slices import (
    FIRST_TIME,
    MIXED,
    REACTIVATION,
    age_band,
    age_band_labels,
)
from bank_recsys.evaluation.stats import (
    effect_summary,
    holm,
    paired_bootstrap_ci,
    wilcoxon_signed_rank,
)
from bank_recsys.split import TEST, VALIDATION

LABELS = {
    "popularity": "Popularity",
    "reactivation": "Re-activation",
    "cf": "CF",
    "lightgbm": "LightGBM",
    "hybrid": "Hybrid",
}


def compare(adders: pl.DataFrame, a: str, b: str, stats_cfg: dict, seed: int) -> dict:
    """One paired comparison, A minus B, on the same customers."""
    metric = stats_cfg["primary_metric"]

    def difference(name: str) -> np.ndarray:
        return (adders[f"{name}_{a}"] - adders[f"{name}_{b}"]).to_numpy()

    def interval(values: np.ndarray) -> list[float]:
        return list(paired_bootstrap_ci(values, stats_cfg["n_resamples"], seed, stats_cfg["alpha"]))

    primary = difference(metric)
    return {
        "a": a,
        "b": b,
        "mean_a": float(adders[f"{metric}_{a}"].mean()),
        "mean_b": float(adders[f"{metric}_{b}"].mean()),
        **effect_summary(primary),
        "ci95": interval(primary),
        "wilcoxon": wilcoxon_signed_rank(primary),
        "ndcg": {
            "mean_difference": float(difference("ndcg").mean()),
            "ci95": interval(difference("ndcg")),
        },
    }


def slice_table(adders: pl.DataFrame, group: np.ndarray, order: list[str], metric: str) -> list:
    """MAP of LightGBM and re-activation for each group of adders, with n."""
    rows = []
    for value in order:
        members = adders.filter(pl.Series(group == value))
        if members.height == 0:
            continue
        lightgbm = float(members[f"{metric}_lightgbm"].mean())
        reactivation = float(members[f"{metric}_reactivation"].mean())
        rows.append(
            {
                "group": value,
                "n": members.height,
                "map_lightgbm": lightgbm,
                "map_reactivation": reactivation,
                "difference": lightgbm - reactivation,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=[VALIDATION, TEST], default=TEST)
    args = parser.parse_args()

    cfg = load_config()
    stats_cfg = cfg["stats"]
    k = cfg["evaluation"]["top_k"]
    metric = stats_cfg["primary_metric"]
    scores = pl.read_parquet(Path(cfg["evaluation"]["per_customer_dir"]) / f"{args.split}.parquet")
    adders = scores.filter(pl.col("is_adder"))

    comparisons = [
        compare(adders, a, b, stats_cfg, cfg["seed"]) for a, b in stats_cfg["comparisons"]
    ]
    adjusted = holm([c["wilcoxon"]["p_value"] for c in comparisons])
    for comparison, p in zip(comparisons, adjusted, strict=True):
        comparison["wilcoxon"]["holm_p_value"] = p

    bands = age_band(adders["age"].cast(pl.Float64).to_numpy(), stats_cfg["age_bands"])
    joined = adders["joined_recently"].cast(pl.Float64).fill_null(-1).to_numpy()
    joined = np.select([joined == 1, joined == 0], ["recently joined", "others"], "unknown")
    results = {
        "split": args.split,
        "customers": scores.height,
        "adders": adders.height,
        "primary_metric": f"per-customer AP@{k} on adders",
        "n_resamples": stats_cfg["n_resamples"],
        "seed": cfg["seed"],
        "alpha": stats_cfg["alpha"],
        "note": (
            "Customers with no add score 0 under every model, so an all-customers mean "
            "difference is the adders' difference times the share of adders."
        ),
        "comparisons": comparisons,
        "slices_lightgbm_vs_reactivation": {
            "add_type": slice_table(
                adders, adders["add_type"].to_numpy(), [REACTIVATION, FIRST_TIME, MIXED], metric
            ),
            "joined_recently": slice_table(
                adders, joined, ["recently joined", "others", "unknown"], metric
            ),
            "age_band": slice_table(adders, bands, age_band_labels(stats_cfg["age_bands"]), metric),
        },
    }

    suffix = "" if args.split == TEST else f"_{args.split}"
    results_file = Path(stats_cfg["results_file"])
    results_file = results_file.with_name(f"{results_file.stem}{suffix}.json")
    results_file.write_text(json.dumps(results, indent=2))
    forest_plot(
        [
            {
                "label": f"{LABELS[c['a']]} − {LABELS[c['b']]}",
                "mean": c["mean_difference"],
                "low": c["ci95"][0],
                "high": c["ci95"][1],
            }
            for c in comparisons
        ],
        Path(stats_cfg["plots_dir"]) / f"forest{suffix}.png",
        f"Paired differences in MAP@{k}, {args.split} month ({adders.height:,} adders)",
        f"Mean per-customer AP@{k} difference with 95% paired bootstrap interval",
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
