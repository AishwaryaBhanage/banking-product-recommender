"""Load the YAML config that holds every path and parameter."""

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("configs/config.yaml")


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Read the config file into a plain dictionary."""
    with open(path) as f:
        return yaml.safe_load(f)
