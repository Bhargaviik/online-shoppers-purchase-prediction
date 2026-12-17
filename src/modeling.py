"""Model definitions, grid search on the training set, and saving small artifacts."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from xgboost import XGBClassifier

from src.features import build_pipeline

MODELS = ["logistic_regression", "random_forest", "xgboost", "hist_gradient_boosting"]


def base_estimator(name: str, seed: int):
    if name == "logistic_regression":
        return LogisticRegression(max_iter=5000, random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(n_jobs=1, random_state=seed)
    if name == "xgboost":
        return XGBClassifier(tree_method="hist", n_jobs=1, random_state=seed, eval_metric="aucpr")
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(early_stopping=False, random_state=seed)
    raise ValueError(name)


def param_grid(name: str, cfg: dict, y_train: pd.Series) -> dict:
    """Grid from config.yaml with 'model__' prefixes; 'balanced' for xgboost becomes a number."""
    grid = {}
    for key, values in cfg["tuning"][name].items():
        if name == "xgboost" and key == "scale_pos_weight":
            ratio = float((y_train == 0).sum() / (y_train == 1).sum())
            values = [ratio if v == "balanced" else v for v in values]
        grid[f"model__{key}"] = values
    return grid


def grid_search(name: str, features: list[str], X: pd.DataFrame, y: pd.Series, cfg: dict,
                n_jobs: int = -1) -> GridSearchCV:
    """Stratified k-fold grid search scored by PR-AUC (average precision); refits the best on all of X."""
    seed = cfg["random_seed"]
    pipe = build_pipeline(features, base_estimator(name, seed), scale=(name == "logistic_regression"),
                          smote=False, min_frequency=cfg["preprocessing"]["min_frequency"], seed=seed)
    cv = StratifiedKFold(n_splits=cfg["cv"]["n_splits"], shuffle=True, random_state=seed)
    search = GridSearchCV(pipe, param_grid(name, cfg, y), scoring="average_precision", cv=cv,
                          n_jobs=n_jobs, refit=True, return_train_score=False)
    return search.fit(X, y)


def cv_table(search: GridSearchCV) -> pd.DataFrame:
    """All grid points with mean/std CV PR-AUC, best first."""
    res = pd.DataFrame(search.cv_results_)
    # None -> "None" so it is not shown as NaN, and integer settings stay integers
    params = res["params"].apply(lambda p: {k.removeprefix("model__"): ("None" if v is None else v) for k, v in p.items()})
    out = pd.DataFrame(list(params), dtype=object)
    out["cv_pr_auc_mean"] = res["mean_test_score"]
    out["cv_pr_auc_std"] = res["std_test_score"]
    out["rank"] = res["rank_test_score"]
    return out.sort_values("rank").reset_index(drop=True)


def save_model(model, models_dir: Path, name: str) -> tuple[Path, float]:
    """joblib-compress a fitted pipeline; returns the path and size in MB."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / f"{name}.joblib"
    joblib.dump(model, path, compress=3)
    return path, path.stat().st_size / 1e6
