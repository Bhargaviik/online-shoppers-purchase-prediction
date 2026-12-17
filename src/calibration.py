"""Probability calibration fitted on TRAINING data only (cross-validated).

The declared final model stays as it is (fitted on the whole training set). A calibrator
maps its scores to probabilities. The calibrator is fitted on out-of-fold training scores,
which is what CalibratedClassifierCV(cv=..., ensemble=False) does.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict

METHODS = ["none", "sigmoid", "isotonic"]   # in order of simplicity


class ScorePassThrough(ClassifierMixin, BaseEstimator):
    """Treats a single column of scores as the positive-class probability (for fitting a calibrator on scores)."""

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        s = np.asarray(X, dtype=float)[:, 0]
        return np.column_stack([1 - s, s])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_cv(n_splits: int, seed: int) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def oof_scores(model, X, y, cv) -> np.ndarray:
    """Out-of-fold scores on the training set: each row is scored by a copy fitted without it."""
    return cross_val_predict(clone(model), X, y, cv=cv, method="predict_proba")[:, 1]


def fit_score_calibrator(scores, y, method: str):
    """scikit-learn's sigmoid or isotonic calibrator, fitted on (score, outcome) pairs."""
    s = np.asarray(scores, dtype=float).reshape(-1, 1)
    frozen = FrozenEstimator(ScorePassThrough().fit(s, y))
    return CalibratedClassifierCV(frozen, method=method, ensemble=False).fit(s, y)


def apply_calibrator(calibrator, scores) -> np.ndarray:
    if calibrator is None:
        return np.asarray(scores, dtype=float)
    return calibrator.predict_proba(np.asarray(scores, dtype=float).reshape(-1, 1))[:, 1]


def compare_calibrators(oof, y, cv) -> pd.DataFrame:
    """Brier score and log loss of none / sigmoid / isotonic on held-out folds of the
    out-of-fold training scores (a second cross-validation level, training data only)."""
    oof, y = np.asarray(oof, dtype=float), np.asarray(y)
    rows = []
    for method in METHODS:
        brier, ll = [], []
        for fit_idx, hold_idx in cv.split(oof.reshape(-1, 1), y):
            cal = None if method == "none" else fit_score_calibrator(oof[fit_idx], y[fit_idx], method)
            p = np.clip(apply_calibrator(cal, oof[hold_idx]), 1e-6, 1 - 1e-6)
            brier.append(brier_score_loss(y[hold_idx], p))
            ll.append(log_loss(y[hold_idx], p, labels=[0, 1]))
        rows.append({"method": method, "cv_brier_mean": np.mean(brier), "cv_brier_std": np.std(brier),
                     "cv_log_loss_mean": np.mean(ll)})
    return pd.DataFrame(rows)


def choose_method(table: pd.DataFrame) -> str:
    """Lowest training-CV Brier score; on an exact tie the simpler method (order of METHODS)."""
    t = table.assign(order=table["method"].map(METHODS.index))
    return t.sort_values(["cv_brier_mean", "order"]).iloc[0]["method"]
