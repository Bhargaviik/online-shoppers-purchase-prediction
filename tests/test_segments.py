import numpy as np
import pandas as pd

from src.segments import INPUTS, choose_k, elbow_k, k_scan, make_segmenter, share_table, stability, wilson_ci


def test_elbow_and_choice_rule():
    scan = pd.DataFrame({"k": [2, 3, 4, 5], "inertia": [100.0, 60.0, 30.0, 25.0],
                         "silhouette": [0.30, 0.45, 0.43, 0.35], "smallest_cluster_share": [0.4, 0.1, 0.06, 0.02]})
    stab = pd.DataFrame({"k": [2, 3, 4, 5], "ari_min": [1.0, 1.0, 0.95, 1.0]})
    assert elbow_k(scan) == 4                       # bends: k3 = 40-30 = 10, k4 = 30-5 = 25
    assert choose_k(scan, stab, tol=0.03, min_share=0.05, min_ari=0.9)[0] == 4
    assert choose_k(scan, stab, tol=0.01, min_share=0.05, min_ari=0.9)[0] == 3


def test_wilson_interval_with_zero_successes():
    lo, hi = wilson_ci(0, 24)
    assert lo < 1e-12 and 0.1 < hi < 0.2


def _blobs(n=300, seed=0):
    rng = np.random.default_rng(seed)
    centre = np.repeat([0.0, 5.0], n // 2)
    data = {c: np.abs(centre + rng.normal(scale=0.3, size=n)) for c in INPUTS}
    return pd.DataFrame(data)


def test_inputs_exclude_target_and_pagevalues():
    assert "Revenue" not in INPUTS and "PageValues" not in INPUTS and "SpecialDay" not in INPUTS


def test_two_clear_groups_are_found_and_stable():
    X = _blobs()
    scan = k_scan(X, [2, 3], seed=0, n_init=3).set_index("k")
    assert scan.loc[2, "silhouette"] > scan.loc[3, "silhouette"]
    assert stability(X, [2], seeds=[0, 1, 2], n_init=3)["ari_min"].item() == 1.0


def test_new_rows_are_assigned_with_the_fitted_objects():
    X = _blobs()
    seg = make_segmenter(2, seed=0, n_init=3).fit(X)
    assert set(seg.predict(X.iloc[:5])) <= {0, 1}


def test_share_table_rows_sum_to_one():
    df = pd.DataFrame({"segment": [0, 0, 1, 1], "v": ["a", "b", "a", "a"]})
    assert np.allclose(share_table(df, "segment", "v").sum(axis=1), 1.0)
