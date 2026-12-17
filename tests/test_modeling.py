"""Tests for src/modeling.py: grid prefixes, the PCA pipeline and the final-model rule."""
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.features import FEATURE_SETS, build_pipeline, clean, make_splits, split_columns
from src.modeling import param_grid, select_final
from tests.test_features import CFG, make_sessions


def test_param_grid_prefixes():
    cfg = {"tuning": {"pca_logistic_regression": {"encode__pca__n_components": [2, 4], "alpha": [1.0]},
                      "svm_rbf": {"estimator__C": [1.0]}}}
    y = pd.Series([0, 0, 1])
    assert param_grid("pca_logistic_regression", cfg, y) == {"encode__pca__n_components": [2, 4],
                                                             "model__alpha": [1.0]}
    assert param_grid("svm_rbf", cfg, y) == {"model__estimator__C": [1.0]}


def test_pca_pipeline_replaces_numeric_columns_only():
    df, _ = clean(make_sessions())
    train = make_splits(df, CFG)["train"]
    feats = FEATURE_SETS["B_no_pagevalues"]
    pipe = build_pipeline(feats, LogisticRegression(max_iter=1000), scale=True, smote=False,
                          min_frequency=0.01, seed=42, pca=True)
    pipe.set_params(encode__pca__n_components=3).fit(train[feats], train["Revenue"].astype(int))
    encode = pipe.named_steps["encode"]
    log_num, plain_num, cat = split_columns(feats)
    assert encode.named_transformers_["pca"].n_components_ == 3
    assert set(encode.named_transformers_["pca"].feature_names_in_) == set(log_num + plain_num)
    n_onehot = len(encode.named_transformers_["onehot"].get_feature_names_out())
    assert pipe.named_steps["model"].coef_.shape[1] == 3 + n_onehot   # 3 components + one-hot columns


def scores(rows):
    return pd.DataFrame(rows, columns=["set", "model", "pr_auc", "brier"])


def test_select_final_highest_pr_auc_when_clear():
    out = select_final(scores([("B", "random_forest", 0.40, 0.20), ("B", "logistic_regression", 0.35, 0.10)]))
    assert out.loc[0, "final_model"] == "random_forest"


def test_select_final_prefers_simpler_within_tolerance():
    out = select_final(scores([("B", "random_forest", 0.400, 0.20), ("B", "lda", 0.392, 0.15),
                               ("B", "logistic_regression", 0.395, 0.12)]))
    # both linear models are within 0.01 of the forest; of the two, the lower Brier score wins
    assert out.loc[0, "final_model"] == "logistic_regression"


def test_select_final_same_tier_uses_brier():
    out = select_final(scores([("A", "random_forest", 0.7242, 0.09), ("A", "xgboost", 0.7221, 0.08),
                               ("A", "logistic_regression", 0.6278, 0.10)]))
    assert out.loc[0, "final_model"] == "xgboost"
    assert "has a lower Brier score than random_forest" in out.loc[0, "reason"]
