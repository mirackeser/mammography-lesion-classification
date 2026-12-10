import numpy as np
import pytest
from sklearn.metrics import accuracy_score

from sklearn.metrics import f1_score

from src.stats import bootstrap_ci, mcnemar_test, paired_bootstrap_diff, roc_auc_ovr, soft_vote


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


_YT = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]
_YP = [0, 1, 2, 2, 0, 1, 3, 3, 1, 1, 2, 0]


def _macro_f1(y, p):
    return f1_score(y, p, average="macro", labels=range(4), zero_division=0)


def test_bootstrap_ci_without_groups_is_unchanged():
    """groups=None: grup eklenmeden önceki çıktıyla birebir aynı (eski değer sabitlendi)."""
    assert bootstrap_ci(_YT, _YP, accuracy_score, n_boot=200, seed=3) == (
        0.6666666666666666, 0.4166666666666667, 0.9166666666666666)


@pytest.mark.parametrize("metric", [accuracy_score, _macro_f1])
def test_grouped_bootstrap_ignores_row_duplication_within_group(metric):
    """Her grup tek görüntünün k kez tekrarı ise grup bazlı CI, tekilleştirilmiş veriyle aynı olmalı."""
    k = 3
    yt, yp = np.array(_YT), np.array(_YP)
    groups = np.array([f"P{i}" for i in range(len(yt))])
    dedup = bootstrap_ci(yt, yp, metric, n_boot=300, seed=5, groups=groups)
    dup = bootstrap_ci(np.repeat(yt, k), np.repeat(yp, k), metric, n_boot=300, seed=5, groups=np.repeat(groups, k))
    assert dup == pytest.approx(dedup)


def test_grouped_bootstrap_is_wider_than_image_level_with_a_big_group():
    """Tek hastada çok görüntü: hasta düzeyinde yeniden örnekleme daha geniş aralık verir."""
    rng = np.random.default_rng(0)
    yt = np.concatenate([np.zeros(20, int), rng.integers(0, 4, 30)])
    yp = np.concatenate([np.zeros(20, int), rng.integers(0, 4, 30)])
    groups = np.concatenate([np.full(20, "BIG"), [f"P{i}" for i in range(30)]])
    _, lo_i, hi_i = bootstrap_ci(yt, yp, accuracy_score, n_boot=500, seed=1)
    _, lo_g, hi_g = bootstrap_ci(yt, yp, accuracy_score, n_boot=500, seed=1, groups=groups)
    assert (hi_g - lo_g) > (hi_i - lo_i)


def test_paired_bootstrap_diff_identical_predictions_is_zero():
    assert paired_bootstrap_diff(_YT, _YP, _YP, accuracy_score, n_boot=100) == (0.0, 0.0, 0.0)
    g = np.arange(12) // 3
    assert paired_bootstrap_diff(_YT, _YP, _YP, accuracy_score, n_boot=100, groups=g) == (0.0, 0.0, 0.0)


def test_paired_bootstrap_diff_point_and_sign():
    better = list(_YT)
    d, lo, hi = paired_bootstrap_diff(_YT, better, _YP, accuracy_score, n_boot=500, seed=0)
    assert d == pytest.approx(1.0 - accuracy_score(_YT, _YP))
    assert lo > 0 and hi <= 1.0 and lo <= d <= hi
