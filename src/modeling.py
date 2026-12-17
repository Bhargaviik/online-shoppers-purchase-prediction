"""Model definitions, grid search on the training set, final-model rule, and saving small artifacts."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.features import build_pipeline

MODELS = ["logistic_regression", "random_forest", "xgboost", "hist_gradient_boosting"]   # Stage 3
ADDENDUM_MODELS = ["svm_rbf", "lda", "pca_logistic_regression"]                           # Stage 3 addendum
# Distance- or variance-based models need log1p + standardised numeric columns
SCALED = {"logistic_regression", "svm_rbf", "lda", "pca_logistic_regression"}
# Complexity tiers for the tie-break of the final-model rule: 1 = linear model, few parameters
# (easy to explain); 2 = non-linear (kernel or tree ensemble)
TIER = {"logistic_regression": 1, "lda": 1, "pca_logistic_regression": 1,
        "svm_rbf": 2, "random_forest": 2, "xgboost": 2, "hist_gradient_boosting": 2}


def base_estimator(name: str, seed: int):
    if name in ("logistic_regression", "pca_logistic_regression"):
        return LogisticRegression(max_iter=5000, random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(n_jobs=1, random_state=seed)
    if name == "xgboost":
        return XGBClassifier(tree_method="hist", n_jobs=1, random_state=seed, eval_metric="aucpr")
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(early_stopping=False, random_state=seed)
    if name == "svm_rbf":
        # SVC has no probabilities of its own (probability=True is deprecated in scikit-learn 1.10):
        # a sigmoid (Platt) calibration is fitted on 3 inner folds of the data passed to fit()
        return CalibratedClassifierCV(SVC(kernel="rbf", random_state=seed), method="sigmoid", cv=3)
    if name == "lda":
        return LinearDiscriminantAnalysis(solver="lsqr")
    raise ValueError(name)


def param_grid(name: str, cfg: dict, y_train: pd.Series) -> dict:
    """Grid from config.yaml. Keys get a 'model__' prefix unless they already address a
    pipeline step (encode__...); 'balanced' for xgboost becomes the class ratio."""
    grid = {}
    for key, values in cfg["tuning"][name].items():
        if name == "xgboost" and key == "scale_pos_weight":
            ratio = float((y_train == 0).sum() / (y_train == 1).sum())
            values = [ratio if v == "balanced" else v for v in values]
        grid[key if key.startswith(("encode__", "prep__")) else f"model__{key}"] = values
    return grid


def make_pipeline(name: str, features: list[str], cfg: dict):
    seed = cfg["random_seed"]
    return build_pipeline(features, base_estimator(name, seed), scale=name in SCALED, smote=False,
                          min_frequency=cfg["preprocessing"]["min_frequency"], seed=seed,
                          pca=(name == "pca_logistic_regression"))


def grid_search(name: str, features: list[str], X: pd.DataFrame, y: pd.Series, cfg: dict,
                n_jobs: int = -1) -> GridSearchCV:
    """Stratified k-fold grid search scored by PR-AUC (average precision); refits the best on all of X."""
    seed = cfg["random_seed"]
    cv = StratifiedKFold(n_splits=cfg["cv"]["n_splits"], shuffle=True, random_state=seed)
    search = GridSearchCV(make_pipeline(name, features, cfg), param_grid(name, cfg, y),
                          scoring="average_precision", cv=cv, n_jobs=n_jobs, refit=True,
                          return_train_score=False)
    return search.fit(X, y)


def short_name(param: str) -> str:
    """model__estimator__C -> C, encode__pca__n_components -> n_components."""
    return param.split("__")[-1]


def cv_table(search: GridSearchCV) -> pd.DataFrame:
    """All grid points with mean/std CV PR-AUC, best first."""
    res = pd.DataFrame(search.cv_results_)
    # None -> "None" so it is not shown as NaN, and integer settings stay integers
    params = res["params"].apply(lambda p: {short_name(k): ("None" if v is None else v) for k, v in p.items()})
    out = pd.DataFrame(list(params), dtype=object)
    out["cv_pr_auc_mean"] = res["mean_test_score"]
    out["cv_pr_auc_std"] = res["std_test_score"]
    out["rank"] = res["rank_test_score"]
    return out.sort_values("rank").reset_index(drop=True)


def select_final(scores: pd.DataFrame, tol: float = 0.01) -> pd.DataFrame:
    """Final-model rule, applied per feature set on VALIDATION scores (never test):
    1. highest PR-AUC wins;
    2. every model within `tol` of that PR-AUC is a contender; among contenders the
       simplest complexity tier wins (TIER), then the lowest Brier score (better calibrated).
    `scores` needs columns set, model, pr_auc, brier. Returns one row per set with the reason."""
    rows = []
    for set_name, g in scores.groupby("set", sort=False):
        g = g.assign(tier=g["model"].map(TIER))
        top = g.loc[g["pr_auc"].idxmax()]
        contenders = g[g["pr_auc"] >= top["pr_auc"] - tol]
        pick = contenders.sort_values(["tier", "brier", "pr_auc"], ascending=[True, True, False]).iloc[0]
        others = contenders[contenders["model"] != pick["model"]]
        if others.empty:
            reason = f"highest validation PR-AUC; no other model within {tol}"
        else:
            simpler = others["tier"] > pick["tier"]
            parts = []
            if simpler.any():
                parts.append(f"simpler than {', '.join(others.loc[simpler, 'model'])}")
            if (~simpler).any():
                parts.append(f"has a lower Brier score than {', '.join(others.loc[~simpler, 'model'])}")
            lead = ("highest validation PR-AUC" if pick["model"] == top["model"]
                    else f"within {tol} of the highest PR-AUC ({top['model']} {top['pr_auc']:.4f})")
            reason = f"{lead}; among models within {tol} it " + " and ".join(
                ("is " + p) if p.startswith("simpler") else p for p in parts)
        rows.append({"set": set_name, "final_model": pick["model"], "pr_auc": pick["pr_auc"],
                     "brier": pick["brier"], "best_pr_auc_model": top["model"],
                     "contenders_within_tol": ", ".join(contenders["model"]), "reason": reason})
    return pd.DataFrame(rows)


def save_model(model, models_dir: Path, name: str) -> tuple[Path, float]:
    """joblib-compress a fitted pipeline; returns the path and size in MB."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / f"{name}.joblib"
    joblib.dump(model, path, compress=3)
    return path, path.stat().st_size / 1e6
