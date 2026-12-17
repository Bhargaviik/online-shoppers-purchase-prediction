"""Ranking metrics for imbalanced targets and cross-validation helpers."""
import numpy as np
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
