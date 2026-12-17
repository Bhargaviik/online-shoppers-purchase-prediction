"""Checks on the committed artifacts and on numbers reported in the project log.

Tests that need the raw CSV (not committed, see README) are skipped when it is missing,
for example in GitHub Actions.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.business import baselines, decide_with_margin, profit_at_threshold, threshold_grid
from src.calibration import apply_calibrator
from src.config import load_config
from src.data import TARGET
from src.features import FEATURE_SETS

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config()
RAW = Path(CFG["data"]["raw_path"])
needs_raw = pytest.mark.skipif(not RAW.exists(), reason="raw CSV not available (not committed)")
MANIFEST = json.loads((ROOT / "models" / "final_models.json").read_text(encoding="utf-8"))
FROZEN = json.loads((ROOT / "reports" / "tables" / "stage4_frozen_decisions.json").read_text(encoding="utf-8"))
BIZ = CFG["business"]


# ---------- split on the real data ----------

@needs_raw
def test_real_split_is_disjoint_stratified_and_matches_the_log():
    from src.data import load_raw
    from src.features import clean, make_splits
    df, report = clean(load_raw(RAW))
    assert report["dropped"] == 125 and len(df) == 12205
    parts = make_splits(df, CFG)
    idx = {k: set(v.index) for k, v in parts.items()}
    assert not (idx["train"] & idx["validation"]) and not (idx["train"] & idx["test"]) and not (idx["validation"] & idx["test"])
    assert sum(len(v) for v in idx.values()) == len(df)
    assert [len(parts[k]) for k in ("train", "validation", "test")] == [8543, 1831, 1831]
    assert [int(parts[k][TARGET].sum()) for k in ("train", "validation", "test")] == [1336, 286, 286]
    overall = df[TARGET].mean()
    for part in parts.values():
        assert abs(part[TARGET].mean() - overall) < 0.001


# ---------- manifest and model files ----------

def test_manifest_files_exist_and_fit_together():
    assert MANIFEST["main_set"] in FEATURE_SETS
    assert {m["set"] for m in MANIFEST["models"]} == set(FEATURE_SETS)
    frozen = {m["set"]: m for m in FROZEN["models"]}
    for m in MANIFEST["models"]:
        assert (ROOT / m["file"]).exists(), m["file"]
        assert m["set"] in m["file"] and m["model"] in m["file"]
        assert m["threshold"] == frozen[m["set"]]["threshold"]
        assert m["calibration"] == frozen[m["set"]]["calibration"]
        if m["calibration"] == "none":
            assert m["calibrator_file"] is None
        else:
            assert (ROOT / m["calibrator_file"]).exists(), m["calibrator_file"]
            assert m["calibration"] in m["calibrator_file"]
        model = joblib.load(ROOT / m["file"])
        assert list(model.feature_names_in_) == FEATURE_SETS[m["set"]]
        assert hasattr(model, "predict_proba")


def test_saved_calibrators_never_reverse_the_order_of_scores():
    scores = np.linspace(0, 1, 2001)
    for m in MANIFEST["models"]:
        if not m["calibrator_file"]:
            continue
        cal = apply_calibrator(joblib.load(ROOT / m["calibrator_file"]), scores)
        assert np.all(np.diff(cal) >= 0), m["calibrator_file"]
        assert cal.min() >= 0 and cal.max() <= 1


# ---------- profit formula against the Stage 4 numbers ----------

def _sessions_from_confusion(tp, fp, fn, tn):
    """Outcomes and scores that reproduce a confusion matrix at threshold 0.5."""
    y = np.r_[np.ones(tp), np.zeros(fp), np.ones(fn), np.zeros(tn)]
    p = np.r_[np.full(tp + fp, 0.9), np.zeros(fn + tn)]
    return y, p


def test_profit_formula_reproduces_stage4_test_numbers():
    metrics = pd.read_csv(ROOT / "reports" / "tables" / "stage4_test_metrics.csv").set_index("set")
    expected = {"B_no_pagevalues": 7665.0, "A_all": 10350.0, "C_session_start": 6085.0}   # PROJECT_LOG Stage 4
    for s, profit in expected.items():
        r = metrics.loc[s]
        y, p = _sessions_from_confusion(int(r["TP"]), int(r["FP"]), int(r["FN"]), int(r["TN"]))
        got = profit_at_threshold(y, p, 0.5, BIZ["cost_per_intervention"], BIZ["value_per_conversion"], BIZ["uplift_rate"])
        assert got == profit == r["profit_model"]
        assert baselines(y, 0, BIZ["cost_per_intervention"], BIZ["value_per_conversion"], BIZ["uplift_rate"])["everybody"] == 5145.0


@needs_raw
def test_validation_profit_at_the_frozen_threshold_matches_stage4():
    from src.data import load_raw
    from src.features import clean, make_splits, xy
    df, _ = clean(load_raw(RAW))
    val = make_splits(df, CFG)["validation"]
    m = next(x for x in MANIFEST["models"] if x["set"] == MANIFEST["main_set"])
    X, y = xy(val, FEATURE_SETS[m["set"]])
    p = apply_calibrator(joblib.load(ROOT / m["calibrator_file"]), joblib.load(ROOT / m["file"]).predict_proba(X)[:, 1])
    assert profit_at_threshold(y, p, m["threshold"], BIZ["cost_per_intervention"], BIZ["value_per_conversion"], BIZ["uplift_rate"]) == 7675.0
    assert round(float((p >= m["threshold"]).mean()), 4) == 0.6253


# ---------- minimum-profit margin ----------

def test_margin_says_contact_nobody_when_profit_is_too_small():
    # Like the 17 losing sensitivity scenarios: break-even 0.5, a strict threshold finds a few lucky sessions
    y = np.r_[1, 1, 0, 0, np.zeros(200)]
    p = np.r_[0.62, 0.61, 0.60, 0.60, np.full(200, 0.05)]
    d = decide_with_margin(y, p, threshold_grid(0.005), cost=10, value=20, uplift=1.0, min_profit=100, min_contacts=50)
    assert d["contact"] is False and d["threshold"] is None
    assert d["best_profit"] > 0 and "contact nobody" in d["reason"]


def test_margin_keeps_the_threshold_when_profit_is_clear():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 2000)
    y = (rng.uniform(0, 1, 2000) < p).astype(int)
    d = decide_with_margin(y, p, threshold_grid(0.005), cost=5, value=50, uplift=1.0, min_profit=100, min_contacts=50)
    assert d["contact"] is True and d["threshold"] is not None and d["best_profit"] >= 100
