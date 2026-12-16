"""Load the raw sessions data and define column groups."""
from pathlib import Path

import pandas as pd

TARGET = "Revenue"

# Calendar order of the labels as they appear in the raw file ("June" is spelled out).
MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

PAGE_COUNT_COLS = ["Administrative", "Informational", "ProductRelated"]
DURATION_COLS = [f"{c}_Duration" for c in PAGE_COUNT_COLS]
GA_METRIC_COLS = ["BounceRates", "ExitRates", "PageValues"]
NUMERIC_COLS = PAGE_COUNT_COLS + DURATION_COLS + GA_METRIC_COLS + ["SpecialDay"]
CODE_COLS = ["OperatingSystems", "Browser", "Region", "TrafficType"]  # integer codes for categories
CATEGORICAL_COLS = ["Month", "VisitorType", "Weekend"] + CODE_COLS


def load_raw(path: Path) -> pd.DataFrame:
    """Read the raw CSV unchanged (pandas parses Weekend and Revenue as bool)."""
    return pd.read_csv(path)
