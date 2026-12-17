"""Tests for src/business.py, src/calibration.py and the Stage 4 helpers in src/evaluation.py."""
import numpy as np
import pytest

from src.business import (baselines, break_even, choose_threshold, profit_at_threshold, profit_curve,
                          profit_top_share, threshold_grid)
from src.calibration import apply_calibrator, choose_method, compare_calibrators, fit_score_calibrator, make_cv
from src.evaluation import bootstrap, gain_table, percentile_ci

Y = np.array([1, 0, 1, 0, 0, 0, 1, 0, 0, 0])
P = np.array([0.9, 0.8, 0.7, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05, 0.0])


def test_break_even_with_placeholder_costs():
    assert break_even(5, 50, 1.0) == pytest.approx(0.10)
    assert break_even(5, 50, 0.5) == pytest.approx(0.20)


def test_profit_curve_matches_direct_count():
    grid = threshold_grid(0.05)
    curve = profit_curve(Y, P, grid, cost=5, value=50, uplift=1.0)
    for _, r in curve.iterrows():
        assert r["profit"] == pytest.approx(profit_at_threshold(Y, P, r["threshold"], 5, 50, 1.0))
    # threshold 0 contacts everybody: 3 buyers x 50 - 10 x 5
    assert curve.loc[curve["threshold"] == 0, "profit"].item() == pytest.approx(100.0)
    assert curve.loc[curve["threshold"] == 0.7, "buyers_contacted"].item() == 2


def test_choose_threshold_takes_highest_of_tied_maxima():
    # contacting the top 3 (p >= 0.7): 2 buyers x 50 - 3 x 5 = 85; top 7 (p >= 0.15): 150 - 35 = 115;
    # thresholds in (0.1, 0.15] all give 115, the highest of them is 0.15
    t = choose_threshold(Y, P, threshold_grid(0.01), cost=5, value=50, uplift=1.0)
    assert t == pytest.approx(0.15)


def test_budget_and_baselines():
    assert profit_top_share(Y, P, 0.3, 5, 50, 1.0) == pytest.approx(2 * 50 - 3 * 5)
    b = baselines(Y, 0.3, 5, 50, 1.0)
    assert b["nobody"] == 0 and b["everybody"] == pytest.approx(100.0)
    assert b["random_same_share"] == pytest.approx(30.0)


def test_gain_table_and_lift():
    g = gain_table(Y, P, [0.3, 1.0]).set_index("contacted_share")
    assert g.loc[0.3, "buyers_captured_share"] == pytest.approx(2 / 3)
    assert g.loc[0.3, "lift"] == pytest.approx((2 / 3) / 0.3)
    assert g.loc[1.0, "lift"] == pytest.approx(1.0)


def test_bootstrap_is_reproducible_and_ci_ordered():
    stats = {"mean_y": lambda idx: Y[idx].mean()}
    a = bootstrap(stats, len(Y), 200, seed=42)
    b = bootstrap(stats, len(Y), 200, seed=42)
    assert a.equals(b) and len(a) == 200
    lo, hi = percentile_ci(a["mean_y"], 0.95)
    assert lo <= Y.mean() <= hi


def test_calibration_fixes_inflated_scores_on_training_cv():
    # scores that are systematically twice too high, as with balanced class weights
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0, 0.4, 4000)
    y = (rng.random(4000) < true_p).astype(int)
    scores = np.clip(2 * true_p, 0, 1)
    table = compare_calibrators(scores, y, make_cv(5, 42)).set_index("method")
    assert table.loc["sigmoid", "cv_brier_mean"] < table.loc["none", "cv_brier_mean"]
    assert choose_method(table.reset_index()) in {"sigmoid", "isotonic"}
    cal = fit_score_calibrator(scores, y, "isotonic")
    assert abs(apply_calibrator(cal, scores).mean() - y.mean()) < 0.01
    assert np.array_equal(apply_calibrator(None, scores), scores)
