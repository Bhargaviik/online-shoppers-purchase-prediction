import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.explain import (impurity_by_original, original_column, partial_dependence_values,
                         permutation_importance_groups, summarise_importance)
from src.features import build_pipeline


def _toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n)
    y = (x0 + rng.normal(scale=0.5, size=n) > 0.8).astype(int)
    return pd.DataFrame({"x0": x0, "x0_copy": x0, "noise": rng.normal(size=n)}), y


def test_unused_column_has_zero_importance():
    X, y = _toy()
    _, long = permutation_importance_groups(lambda d: d["x0"].to_numpy(), X, y,
                                            {"x0": ["x0"], "noise": ["noise"]}, n_repeats=5, seed=1)
    s = summarise_importance(long).set_index("feature")
    assert s.loc["noise", "mean_drop"] == 0.0
    assert s.loc["x0", "mean_drop"] > 0.2


def test_group_drop_exceeds_single_drops_for_redundant_pair():
    X, y = _toy()
    predict = lambda d: (d["x0"] + d["x0_copy"]).to_numpy()   # the information sits in both columns
    _, long = permutation_importance_groups(predict, X, y, {"x0": ["x0"], "x0_copy": ["x0_copy"],
                                                            "pair": ["x0", "x0_copy"]}, n_repeats=10, seed=1)
    s = summarise_importance(long).set_index("feature")["mean_drop"]
    assert s["pair"] > s["x0"] and s["pair"] > s["x0_copy"]


def test_original_column_mapping():
    feats = ["Administrative", "Administrative_Duration", "Month"]
    assert original_column("Administrative_Duration", feats) == "Administrative_Duration"
    assert original_column("Month_Nov", feats) == "Month"


def test_impurity_sums_dummies_back_to_original_columns():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"num": rng.normal(size=300), "Month": rng.choice(["Nov", "May", "Mar"], 300)})
    y = ((X["Month"] == "Nov") | (X["num"] > 1)).astype(int)
    pipe = build_pipeline(["num", "Month"], RandomForestClassifier(n_estimators=20, random_state=0),
                          scale=False, smote=False, min_frequency=0.01, seed=0).fit(X, y)
    s = impurity_by_original(pipe, ["num", "Month"])
    assert list(s.index) == ["num", "Month"]
    assert np.isclose(s.sum(), 1.0)


def test_partial_dependence_sets_the_feature():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [0.0, 0.0, 1.0]})
    pd_vals = partial_dependence_values(lambda d: (d["a"] + d["b"]).to_numpy(), X, "a", [0.0, 5.0])
    assert pd_vals.shape == (2, 3)
    assert np.allclose(pd_vals.mean(axis=1), [1 / 3, 5 + 1 / 3])
