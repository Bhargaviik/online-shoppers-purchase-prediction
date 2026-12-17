"""Tests for src/features.py on synthetic data (the raw CSV is not in the repository)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.features import FEATURE_SETS, build_pipeline, clean, make_splits

CFG = {"random_seed": 42, "split": {"train": 0.70, "validation": 0.15, "test": 0.15}}


@pytest.fixture
def sessions() -> pd.DataFrame:
    return make_sessions()


def make_sessions() -> pd.DataFrame:
    """1,000 synthetic sessions with the raw schema, ~15% buyers, plus 3 exact duplicates."""
    rng = np.random.default_rng(0)
    n = 1000
    df = pd.DataFrame({
        "Administrative": rng.integers(0, 10, n), "Administrative_Duration": rng.exponential(80, n),
        "Informational": rng.integers(0, 3, n), "Informational_Duration": rng.exponential(30, n),
        "ProductRelated": rng.integers(0, 60, n), "ProductRelated_Duration": rng.exponential(1000, n),
        "BounceRates": rng.uniform(0, 0.2, n), "ExitRates": rng.uniform(0, 0.2, n),
        "PageValues": rng.exponential(5, n) * rng.integers(0, 2, n), "SpecialDay": rng.choice([0, 0.2, 1.0], n),
        "Month": rng.choice(["Feb", "Mar", "May", "June", "Nov"], n),
        "OperatingSystems": rng.integers(1, 4, n), "Browser": rng.integers(1, 4, n),
        "Region": rng.integers(1, 5, n), "TrafficType": rng.integers(1, 5, n),
        "VisitorType": rng.choice(["New_Visitor", "Returning_Visitor"], n),
        "Weekend": rng.random(n) < 0.25, "Revenue": rng.random(n) < 0.15,
    })
    return pd.concat([df, df.iloc[:3]], ignore_index=True)


def test_clean_drops_duplicates_and_fixes_june(sessions):
    out, report = clean(sessions)
    assert not out.duplicated().any()
    assert report["dropped"] == 3 and len(out) == len(sessions) - 3
    assert "June" not in set(out["Month"]) and "Jun" in set(out["Month"])


def test_split_sizes_stratified_disjoint_and_reproducible(sessions):
    df, _ = clean(sessions)
    parts = make_splits(df, CFG)
    sizes = {k: len(v) for k, v in parts.items()}
    assert sum(sizes.values()) == len(df)
    assert abs(sizes["train"] / len(df) - 0.70) < 0.01
    assert abs(sizes["test"] / len(df) - 0.15) < 0.01
    idx = [set(p.index) for p in parts.values()]
    assert not (idx[0] & idx[1]) and not (idx[0] & idx[2]) and not (idx[1] & idx[2])
    overall = df["Revenue"].mean()
    for p in parts.values():
        assert abs(p["Revenue"].mean() - overall) < 0.01   # stratified
    again = make_splits(df, CFG)
    assert all(parts[k].index.equals(again[k].index) for k in parts)


@pytest.mark.parametrize("smote", [False, True])
def test_preprocessor_learns_from_training_rows_only(sessions, smote):
    df, _ = clean(sessions)
    parts = make_splits(df, CFG)
    train, test = parts["train"], parts["test"].copy()
    test.loc[test.index[:5], "Browser"] = 99          # a level that never occurs in training
    feats = FEATURE_SETS["A_all"]
    pipe = build_pipeline(feats, LogisticRegression(max_iter=1000), scale=True, smote=smote,
                          min_frequency=0.01, seed=42)
    pipe.fit(train[feats], train["Revenue"].astype(int))

    # Scaler statistics equal those of the training rows (log1p), not of all rows
    scaler = pipe.named_steps["prep"].named_transformers_["log"].named_steps["scale"]
    log_cols = pipe.named_steps["prep"].transformers_[0][2]
    np.testing.assert_allclose(scaler.mean_, np.log1p(train[log_cols]).mean().to_numpy())

    # The test-only level was not learned and is mapped to 'infrequent' at predict time
    grouper = pipe.named_steps["prep"].named_transformers_["cat"]
    assert "99" not in grouper.frequent_["Browser"]
    assert set(grouper.transform(test[["Browser"] + [c for c in grouper.feature_names_in_ if c != "Browser"]])
               ["Browser"].iloc[:5]) == {"infrequent"}

    # Predicting never resamples: one score per test row
    assert len(pipe.predict_proba(test[feats])) == len(test)
