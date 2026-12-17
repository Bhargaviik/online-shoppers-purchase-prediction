"""Stage 6: k-means segmentation of session behaviour (fitted on the training set only)."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.data import DURATION_COLS, PAGE_COUNT_COLS

# Behaviour inputs: page counts and durations (log1p, then standardised) and the two rates (standardised).
# Revenue and PageValues are never inputs; SpecialDay is a calendar column and is used for profiling only.
LOG_INPUTS = PAGE_COUNT_COLS + DURATION_COLS
RATE_INPUTS = ["BounceRates", "ExitRates"]
INPUTS = LOG_INPUTS + RATE_INPUTS


def make_scaler(log_cols=LOG_INPUTS, plain_cols=RATE_INPUTS) -> ColumnTransformer:
    log = Pipeline([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")), ("scale", StandardScaler())])
    return ColumnTransformer([("log", log, list(log_cols)), ("plain", StandardScaler(), list(plain_cols))],
                             verbose_feature_names_out=False).set_output(transform="pandas")


def make_segmenter(k: int, seed: int, n_init: int = 10, **cols) -> Pipeline:
    """Scaler + k-means; fit it on training rows only, then .predict() assigns new sessions."""
    return Pipeline([("scale", make_scaler(**cols)), ("kmeans", KMeans(n_clusters=k, n_init=n_init, random_state=seed))])


def k_scan(X: pd.DataFrame, ks, seed: int, n_init: int = 10) -> pd.DataFrame:
    """Inertia and silhouette score for each k (training data)."""
    rows = []
    for k in ks:
        seg = make_segmenter(k, seed, n_init).fit(X)
        Z = seg.named_steps["scale"].transform(X)
        labels = seg.named_steps["kmeans"].labels_
        rows.append({"k": k, "inertia": seg.named_steps["kmeans"].inertia_,
                     "silhouette": silhouette_score(Z, labels), "smallest_cluster_share": np.bincount(labels).min() / len(labels)})
    return pd.DataFrame(rows)


def stability(X: pd.DataFrame, ks, seeds, n_init: int = 10) -> pd.DataFrame:
    """Adjusted Rand index between the labels of every pair of seeds, per k (1 = identical partitions)."""
    rows = []
    for k in ks:
        labels = [make_segmenter(k, s, n_init).fit(X).named_steps["kmeans"].labels_ for s in seeds]
        aris = [adjusted_rand_score(labels[i], labels[j]) for i in range(len(seeds)) for j in range(i + 1, len(seeds))]
        rows.append({"k": k, "ari_mean": float(np.mean(aris)), "ari_min": float(np.min(aris)), "pairs": len(aris)})
    return pd.DataFrame(rows)


def elbow_k(scan: pd.DataFrame) -> int:
    """k with the largest bend in the inertia curve: the drop into k minus the drop out of k."""
    s = scan.sort_values("k").reset_index(drop=True)
    drop = -s["inertia"].diff()                      # drop[i] = inertia[i-1] - inertia[i]
    bend = drop - drop.shift(-1)                     # bend at k = drop into k - drop out of k
    return int(s.loc[bend.idxmax(), "k"])


def choose_k(scan: pd.DataFrame, stab: pd.DataFrame, tol: float, min_share: float, min_ari: float) -> tuple[int, str]:
    """Elbow k if it passes the checks and its silhouette is within tol of the best passing k; else the best."""
    t = scan.merge(stab, on="k")
    ok = t[(t["smallest_cluster_share"] >= min_share) & (t["ari_min"] >= min_ari)]
    best = ok.loc[ok["silhouette"].idxmax()]
    e = elbow_k(scan)
    if e in set(ok["k"]) and ok.set_index("k").loc[e, "silhouette"] >= best["silhouette"] - tol:
        if e == best["k"]:
            return e, f"k={e} is both the elbow and the best silhouette"
        return e, (f"k={e} is the elbow; its silhouette {ok.set_index('k').loc[e, 'silhouette']:.4f} is within {tol} "
                   f"of the best (k={int(best['k'])}, {best['silhouette']:.4f})")
    return int(best["k"]), f"best silhouette among stable k with segments >= {min_share:.0%}"


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion (works for small n and 0 successes)."""
    if n == 0:
        return (np.nan, np.nan)
    p = successes / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return float(centre - half), float(centre + half)


def share_table(df: pd.DataFrame, segment: str, col: str, top=None) -> pd.DataFrame:
    """Share of each level of `col` within each segment (rows sum to 1)."""
    t = pd.crosstab(df[segment], df[col].astype(str), normalize="index")
    if top:
        keep = df[col].astype(str).value_counts().index[:top]
        t = t[keep].assign(other=1 - t[keep].sum(axis=1))
    return t
