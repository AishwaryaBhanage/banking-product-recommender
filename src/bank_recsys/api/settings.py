"""API settings: environment variables first, then configs/config.yaml.

DATABASE_URL has no default and never lives in a file, so credentials stay out of git.
"""

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from bank_recsys.config import load_config
from bank_recsys.split import parse_month


@dataclass(frozen=True)
class Settings:
    database_url: str
    model_file: Path
    frozen_hashes_file: Path
    features_file: Path
    serving_month: date
    top_n: int
    n_reasons: int
    age_bands: tuple[int, ...]
    rules: dict[str, Any] = field(default_factory=dict)  # empty = no rules


def load_settings(cfg: dict[str, Any] | None = None) -> Settings:
    cfg = cfg if cfg is not None else load_config()
    api = cfg["api"]
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise RuntimeError(
            "DATABASE_URL is not set. Example: "
            "postgresql+psycopg://recsys:<password>@localhost:5433/recsys"
        )
    return Settings(
        database_url=database_url,
        model_file=Path(os.environ.get("MODEL_FILE", api["model_file"])),
        frozen_hashes_file=Path(os.environ.get("FROZEN_HASHES_FILE", api["frozen_hashes_file"])),
        features_file=Path(os.environ.get("FEATURES_FILE", api["features_file"])),
        serving_month=parse_month(api["serving_month"]),
        top_n=int(os.environ.get("TOP_N", api["top_n"])),
        n_reasons=int(api["n_reasons"]),
        age_bands=tuple(cfg["stats"]["age_bands"]),
        rules=api.get("rules", {}),
    )
