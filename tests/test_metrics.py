import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from safegate import metrics


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pr_auc_and_roc_auc_match_sklearn_including_ties(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, 300)
    s = np.round(rng.random(300) + 0.3 * y, 1)  # rounding makes ties
    assert metrics.average_precision(y, s) == pytest.approx(average_precision_score(y, s))
    assert metrics.roc_auc(y, s) == pytest.approx(roc_auc_score(y, s))


def test_at_threshold_counts():
    m = metrics.at_threshold([1, 1, 0, 0], [0.9, 0.2, 0.8, 0.1], 0.5)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 1)
    assert m["recall"] == 0.5 and m["fpr"] == 0.5 and m["precision"] == 0.5


@pytest.mark.parametrize("max_fpr", [0.0, 0.01, 0.05, 0.2])
def test_threshold_at_fpr_respects_the_budget_and_is_lowest(max_fpr):
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 500)
    s = rng.random(500) + 0.5 * y
    t = metrics.threshold_at_fpr(y, s, max_fpr)
    assert metrics.at_threshold(y, s, t)["fpr"] <= max_fpr
    # the next lower benign score would break the budget
    lower = s[(y == 0) & (s < t)].max()
    assert metrics.at_threshold(y, s, lower)["fpr"] > max_fpr


def test_threshold_at_fpr_handles_ties_conservatively():
    # three benign texts tie at the top: blocking any of them blocks all three (FPR 3/4 > 1/4)
    y = [0, 0, 0, 0, 1]
    s = [0.9, 0.9, 0.9, 0.1, 0.95]
    t = metrics.threshold_at_fpr(y, s, 0.25)
    assert metrics.at_threshold(y, s, t) | {} == metrics.at_threshold(y, s, t)
    assert metrics.at_threshold(y, s, t)["fpr"] == 0.0 and metrics.at_threshold(y, s, t)["recall"] == 1.0


def test_best_f1_and_by_type():
    y, s, types = [1, 1, 0, 0], [0.9, 0.7, 0.6, 0.1], ["a", "a", "b", "c"]
    t = metrics.threshold_best_f1(y, s)
    assert metrics.at_threshold(y, s, t)["f1"] == 1.0
    bt = metrics.by_type(y, s, types, t)
    assert bt["a"]["blocked"] == 1.0 and bt["b"]["blocked"] == 0.0 and bt["a"]["label"] == 1


def test_evaluate_shape():
    out = metrics.evaluate([1, 0], [0.9, 0.1], ["x", "y"], {"t": 0.5})
    assert out["pr_auc"] == 1.0 and out["at"]["t"]["recall"] == 1.0 and "by_type" in out["at"]["t"]
