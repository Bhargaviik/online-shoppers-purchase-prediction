"""Stage 5 explainability helpers.

- Permutation importance on the ORIGINAL columns (before one-hot encoding), single or grouped.
- Impurity (model-based) importance of a tree model, summed back from one-hot dummies to original columns.
- Partial dependence on any prediction function (for example calibrated probabilities).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def permutation_importance_groups(predict, X: pd.DataFrame, y, groups: dict, n_repeats: int, seed: int,
                                  metric=average_precision_score) -> tuple[float, pd.DataFrame]:
    """Score drop when the columns of each group are shuffled across rows.

    `predict` maps a DataFrame to scores. `groups` maps a name to a list of columns; the columns of one
    group are shuffled with the SAME row order, so values that belong together stay paired (for example
    ProductRelated and ProductRelated_Duration). A group of one column is ordinary permutation importance.
    Returns the baseline score and one row per group and repeat (drop = baseline - permuted score).
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    base = float(metric(y, predict(X)))
    rows = []
    for name, cols in groups.items():
        for r in range(n_repeats):
            idx = rng.permutation(len(X))
            Xp = X.copy()
            for c in cols:
                Xp[c] = X[c].to_numpy()[idx]
            score = float(metric(y, predict(Xp)))
            rows.append({"feature": name, "repeat": r, "score": score, "drop": base - score})
    return base, pd.DataFrame(rows)


def summarise_importance(long: pd.DataFrame) -> pd.DataFrame:
    """Mean, standard deviation and range of the drop per feature, largest mean first."""
    g = long.groupby("feature", sort=False)["drop"]
    out = pd.DataFrame({"mean_drop": g.mean(), "std_drop": g.std(ddof=1), "min_drop": g.min(), "max_drop": g.max()})
    return out.sort_values("mean_drop", ascending=False).reset_index()


def original_column(name: str, features: list[str]) -> str:
    """Map an encoded column name (e.g. Month_Nov) to its original feature (Month)."""
    if name in features:
        return name
    owners = [f for f in features if name.startswith(f + "_")]
    if not owners:
        raise KeyError(name)
    return max(owners, key=len)


def impurity_by_original(pipeline, features: list[str]) -> pd.Series:
    """Impurity importance of the fitted tree model, with one-hot dummies summed per original feature."""
    names = pipeline.named_steps["encode"].get_feature_names_out()
    imp = pipeline.named_steps["model"].feature_importances_
    s = pd.Series(imp, index=[original_column(n, features) for n in names])
    return s.groupby(level=0).sum().reindex(features)


def quantile_grid(x, upper: float = 0.95, n: int = 30) -> np.ndarray:
    """Grid of feature values at evenly spaced quantiles from the minimum to `upper` (duplicates removed)."""
    return np.unique(np.quantile(np.asarray(x, dtype=float), np.linspace(0, upper, n)))


def partial_dependence_values(predict, X: pd.DataFrame, feature: str, values) -> np.ndarray:
    """Predictions with `feature` set to each value for every row (all other columns unchanged).
    Returns an array (len(values), n_rows): the row means are the partial dependence curve,
    single columns are individual (ICE) curves."""
    out = []
    for v in values:
        Xm = X.copy()
        Xm[feature] = v
        out.append(np.asarray(predict(Xm), dtype=float))
    return np.vstack(out)
