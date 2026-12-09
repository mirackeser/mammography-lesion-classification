import numpy as np
import pytest
from sklearn.metrics import accuracy_score

from src.stats import bootstrap_ci, mcnemar_test, roc_auc_ovr, soft_vote


def test_mcnemar_identical_predictions():
    r = mcnemar_test([0, 1, 2], [0, 1, 1], [0, 1, 1]); assert (r["b"], r["c"], r["p_value"]) == (0, 0, 1.0)


def test_mcnemar_exact_one_sided_disagreement():
    yt = [0] * 10; a = [0] * 10; b = [1] * 10
    r = mcnemar_test(yt, a, b)
    assert (r["b"], r["c"], r["method"]) == (10, 0, "exact") and r["p_value"] == pytest.approx(0.001953, abs=1e-6)


def test_mcnemar_chi2_branch():
    yt = [0] * 40; a = [0] * 30 + [1] * 10; b = [1] * 30 + [0] * 10
    r = mcnemar_test(yt, a, b)
    assert (r["b"], r["c"], r["method"]) == (30, 10, "chi2_cc")
    assert r["statistic"] == pytest.approx((20 - 1) ** 2 / 40)
    assert 0 < r["p_value"] < 0.01


def test_bootstrap_perfect_predictions():
    assert bootstrap_ci([0, 1, 2, 3] * 5, [0, 1, 2, 3] * 5, accuracy_score) == (1.0, 1.0, 1.0)


def test_roc_auc_perfect():
    assert roc_auc_ovr([0, 1, 2, 3], np.eye(4))["macro"] == 1.0


def test_soft_vote_mean():
    assert np.allclose(soft_vote([np.array([[1., 0]]), np.array([[0., 1]])]), [[.5, .5]])
