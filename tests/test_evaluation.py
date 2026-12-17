"""Tests for the top-k ranking metrics in src/evaluation.py."""
import numpy as np

from src.evaluation import precision_at_top_k, recall_at_precision, recall_at_top_k


def test_top_k_metrics_on_known_ranking():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])          # 3 buyers in 10 sessions
    s = np.array([.9, .8, .7, .6, .5, .4, .3, .2, .1, .0])  # buyers ranked 1st, 3rd and last
    assert precision_at_top_k(y, s, 0.2) == 0.5            # top 2: one buyer
    assert recall_at_top_k(y, s, 0.3) == 2 / 3             # top 3: two of three buyers
    assert recall_at_top_k(y, s, 1.0) == 1.0


def test_recall_at_precision_zero_when_target_unreachable():
    y = np.array([0, 0, 1, 1])
    s = np.array([.9, .8, .2, .1])                          # worst possible ranking: precision never >= 0.6
    assert recall_at_precision(y, s, 0.6) == 0.0
    assert recall_at_precision(y, np.array([.1, .2, .8, .9]), 0.99) == 1.0   # perfect ranking
