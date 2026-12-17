"""Ranking metrics for imbalanced targets, gain and lift, bootstrap, and cross-validation helpers."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def recall_at_top_k(y_true, scores, k_share: float) -> float:
    """Share of all buyers found when acting on the top k_share of sessions by score."""
    y_true = np.asarray(y_true)
    k = int(np.ceil(k_share * len(y_true)))
    top = np.argsort(-np.asarray(scores), kind="stable")[:k]
    return float(y_true[top].sum() / y_true.sum())


def precision_at_top_k(y_true, scores, k_share: float) -> float:
    """Share of buyers among the top k_share of sessions by score."""
    y_true = np.asarray(y_true)
    k = int(np.ceil(k_share * len(y_true)))
    top = np.argsort(-np.asarray(scores), kind="stable")[:k]
    return float(y_true[top].mean())


def ranking_report(y_true, scores, k_share: float) -> dict:
    """PR-AUC, ROC-AUC, recall and precision in the top k_share."""
    return {
        "pr_auc": average_precision_score(y_true, scores),
        "roc_auc": roc_auc_score(y_true, scores),
        f"recall_top{int(k_share * 100)}pct": recall_at_top_k(y_true, scores, k_share),
        f"precision_top{int(k_share * 100)}pct": precision_at_top_k(y_true, scores, k_share),
    }


def recall_at_precision(y_true, scores, precision_target: float) -> float:
    """Highest recall reachable at any threshold whose precision is >= precision_target (0 if none)."""
    precision, recall, _ = precision_recall_curve(y_true, scores)
    ok = precision >= precision_target
    return float(recall[ok].max()) if ok.any() else 0.0


def make_scorers(top_k_share: float, precision_target: float) -> dict:
    """Scorers for sklearn's cross_validate; all use predicted probabilities."""
    def proba(est, X):
        return est.predict_proba(X)[:, 1]
    return {
        "pr_auc": lambda est, X, y: average_precision_score(y, proba(est, X)),
        "roc_auc": lambda est, X, y: roc_auc_score(y, proba(est, X)),
        f"recall_top{int(top_k_share * 100)}pct": lambda est, X, y: recall_at_top_k(y, proba(est, X), top_k_share),
        f"recall_at_p{int(precision_target * 100)}": lambda est, X, y: recall_at_precision(y, proba(est, X), precision_target),
    }


def gain_table(y_true, scores, shares) -> pd.DataFrame:
    """Cumulative gain and lift: contacting the top X% of sessions captures Y% of all buyers;
    lift = Y / X (how many times better than contacting at random)."""
    y_true = np.asarray(y_true)
    rows = []
    for share in shares:
        k = int(np.ceil(share * len(y_true)))
        top = np.argsort(-np.asarray(scores), kind="stable")[:k]
        captured = float(y_true[top].sum() / y_true.sum()) if k else 0.0
        rows.append({"contacted_share": share, "contacted": k, "buyers_captured": int(y_true[top].sum()),
                     "buyers_captured_share": captured, "lift": captured / share if share else np.nan})
    return pd.DataFrame(rows)


def bootstrap(stats: dict, n_rows: int, n_resamples: int, seed: int) -> pd.DataFrame:
    """Resample row indices with replacement and evaluate each statistic on every resample.
    `stats` maps a name to a function of an index array. Returns one row per resample."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n_rows, n_rows)
        out.append({name: fn(idx) for name, fn in stats.items()})
    return pd.DataFrame(out)


def percentile_ci(samples, level: float = 0.95) -> tuple[float, float]:
    """Percentile confidence interval from bootstrap samples."""
    a = (1 - level) / 2
    lo, hi = np.percentile(np.asarray(samples, dtype=float), [100 * a, 100 * (1 - a)])
    return float(lo), float(hi)
