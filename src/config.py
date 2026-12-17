"""Load config.yaml and resolve project paths."""
from pathlib import Path
import random

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Read config.yaml, check it, and turn relative paths into absolute ones."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    split = cfg["split"]
    total = split["train"] + split["validation"] + split["test"]
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"Split fractions must sum to 1, got {total}")

    biz = cfg["business"]
    if biz["cost_per_intervention"] <= 0 or biz["value_per_conversion"] <= 0:
        raise ValueError("Costs and values must be positive")
    if not 0 < biz["uplift_rate"] <= 1:
        raise ValueError("uplift_rate must be in (0, 1]")

    if not 0 < cfg["preprocessing"]["min_frequency"] < 1:
        raise ValueError("min_frequency must be a share in (0, 1)")
    cv = cfg["cv"]
    if not (0 < cv["top_k_share"] < 1 and 0 < cv["precision_target"] < 1 and cv["n_splits"] >= 2):
        raise ValueError("cv settings out of range")

    cfg["data"]["raw_path"] = PROJECT_ROOT / cfg["data"]["raw_path"]
    cfg["paths"] = {k: PROJECT_ROOT / v for k, v in cfg["paths"].items()}
    return cfg


def seed_everything(seed: int) -> None:
    """Fix Python and NumPy global seeds; models also get random_state=seed."""
    random.seed(seed)
    np.random.seed(seed)
