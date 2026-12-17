"""Cleaning, feature sets, train/validation/test split and preprocessing pipelines."""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.data import CODE_COLS, DURATION_COLS, PAGE_COUNT_COLS, TARGET

# ---------- cleaning ----------

def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop exact duplicates and rename 'June' to 'Jun'. Returns the clean frame and a report."""
    before = {"rows": len(df), "buyers": int(df[TARGET].sum()), "conversion": float(df[TARGET].mean())}
    out = df.drop_duplicates().reset_index(drop=True)
    out["Month"] = out["Month"].replace({"June": "Jun"})
    after = {"rows": len(out), "buyers": int(out[TARGET].sum()), "conversion": float(out[TARGET].mean())}
    return out, {"before": before, "after": after, "dropped": before["rows"] - after["rows"]}


# ---------- feature sets ----------

SESSION_START = ["Month", "Weekend", "SpecialDay", "VisitorType"] + CODE_COLS
IN_SESSION = PAGE_COUNT_COLS + DURATION_COLS + ["BounceRates", "ExitRates"]

FEATURE_SETS = {
    "A_all": SESSION_START + IN_SESSION + ["PageValues"],
    "B_no_pagevalues": SESSION_START + IN_SESSION,
    "C_session_start": SESSION_START,
}

CATEGORICAL = ["Month", "Weekend", "VisitorType"] + CODE_COLS
LOG1P = PAGE_COUNT_COLS + DURATION_COLS + ["PageValues"]  # right-skewed counts, durations, values


def split_columns(features: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Split a feature list into (log1p numeric, plain numeric, categorical)."""
    cat = [c for c in features if c in CATEGORICAL]
    log_num = [c for c in features if c in LOG1P]
    plain_num = [c for c in features if c not in cat and c not in log_num]
    return log_num, plain_num, cat


# ---------- split ----------

def make_splits(df: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    """Stratified train/validation/test split with the seed and fractions from config."""
    s, seed = cfg["split"], cfg["random_seed"]
    rest, test = train_test_split(df, test_size=s["test"], stratify=df[TARGET], random_state=seed)
    val_share = s["validation"] / (s["train"] + s["validation"])
    train, val = train_test_split(rest, test_size=val_share, stratify=rest[TARGET], random_state=seed)
    return {"train": train, "validation": val, "test": test}


def xy(part: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    return part[features], part[TARGET].astype(int)


# ---------- preprocessing ----------

class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Cast categories to str and map levels seen in < min_frequency of training rows,
    and levels never seen in training, to 'infrequent'. Frequencies come from fit() data only."""

    def __init__(self, min_frequency: float = 0.01):
        self.min_frequency = min_frequency

    def fit(self, X, y=None):
        X = pd.DataFrame(X).astype(str)
        self.frequent_ = {c: set(X[c].value_counts(normalize=True).loc[lambda s: s >= self.min_frequency].index)
                          for c in X.columns}
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        # Fitted column order: sklearn's pandas output relabels columns in this order
        X = pd.DataFrame(X)[list(self.feature_names_in_)].astype(str)
        return pd.DataFrame({c: X[c].where(X[c].isin(self.frequent_[c]), "infrequent") for c in X.columns},
                            index=X.index)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def build_pipeline(features: list[str], estimator, *, scale: bool, smote: bool,
                   min_frequency: float, seed: int, pca: bool = False) -> Pipeline:
    """prep (numeric transform + rare grouping) -> optional SMOTENC -> one-hot -> estimator.

    scale=True: log1p + standardise numeric columns (logistic regression; also needed for
    SMOTE's distance-based neighbours). scale=False: numeric columns untouched (trees).
    SMOTENC sits inside the pipeline, so it only resamples the data passed to fit().
    pca=True: the scaled numeric columns are replaced by their principal components
    (n_components is tuned as encode__pca__n_components); one-hot categories are kept.
    """
    log_num, plain_num, cat = split_columns(features)
    scale = scale or smote or pca  # SMOTE and PCA need comparable scales; trees are unaffected by monotone transforms
    if scale:
        num_steps = [("log", Pipeline([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                                       ("scale", StandardScaler())]), log_num),
                     ("num", StandardScaler(), plain_num)]
    else:
        num_steps = [("num", "passthrough", log_num + plain_num)]
    prep = ColumnTransformer(num_steps + [("cat", RareCategoryGrouper(min_frequency), cat)],
                             verbose_feature_names_out=False).set_output(transform="pandas")
    onehot = ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)
    if pca:
        encode = ColumnTransformer([onehot, ("pca", PCA(random_state=seed), log_num + plain_num)],
                                   remainder="drop", verbose_feature_names_out=False)
    else:
        encode = ColumnTransformer([onehot], remainder="passthrough", verbose_feature_names_out=False)

    steps = [("prep", prep)]
    if smote:
        steps.append(("smote", SMOTENC(categorical_features=cat, random_state=seed)))
    steps += [("encode", encode), ("model", estimator)]
    return Pipeline(steps)
