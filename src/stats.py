"""İstatistiksel karşılaştırmalar: McNemar, bootstrap güven aralığı, ROC AUC, soft voting."""
from typing import Callable

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score


def mcnemar_test(y_true, pred_a, pred_b) -> dict:
    """İki modelin eşleşmiş doğru/yanlış sonuçları için McNemar sınaması.

    b: A doğru, B yanlış; c: A yanlış, B doğru.
    b + c == 0 -> p = 1; b + c < 25 -> tam (binom) sınama; aksi halde süreklilik düzeltmeli χ².
    """
    y_true, pred_a, pred_b = (np.asarray(x) for x in (y_true, pred_a, pred_b))
    ok_a, ok_b = pred_a == y_true, pred_b == y_true
    b = int(np.sum(ok_a & ~ok_b))
    c = int(np.sum(~ok_a & ok_b))
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "statistic": 0.0, "p_value": 1.0, "method": "exact"}
    if n < 25:
        p = float(stats.binomtest(b, n, 0.5).pvalue)
        return {"b": b, "c": c, "statistic": float(min(b, c)), "p_value": p, "method": "exact"}
    stat = float((abs(b - c) - 1) ** 2 / n)
    return {"b": b, "c": c, "statistic": stat, "p_value": float(stats.chi2.sf(stat, 1)), "method": "chi2_cc"}


def _resampler(n: int, groups=None):
    """Bir bootstrap örneklemi için satır indeksleri üreten işlev: rng -> indeks dizisi.

    groups=None: satırlar tek tek (n kez, yerine koyarak). groups verilirse sıralı benzersiz gruplar yerine
    koyarak çekilir ve çekilen her grubun bütün satırları alınır (aynı hastanın görüntüleri birlikte gelir).
    """
    if groups is None:
        return lambda rng: rng.integers(0, n, n)
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    members = np.split(np.argsort(inverse, kind="stable"), np.cumsum(np.bincount(inverse))[:-1])
    n_groups = len(members)
    return lambda rng: np.concatenate([members[g] for g in rng.integers(0, n_groups, n_groups)])


def bootstrap_ci(y_true, y_pred, metric: Callable, n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05, groups=None) -> tuple[float, float, float]:
    """Yüzdelik (percentile) bootstrap: (tüm veride nokta tahmini, alt sınır, üst sınır).

    groups (satır başına grup, ör. hasta kimliği) verilirse yeniden örnekleme gruplar üzerinden yapılır.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    draw = _resampler(len(y_true), groups)
    vals = np.empty(n_boot)
    for i in range(n_boot):
        idx = draw(rng)
        vals[i] = metric(y_true[idx], y_pred[idx])
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(metric(y_true, y_pred)), float(lo), float(hi)


def paired_bootstrap_diff(y_true, pred_a, pred_b, metric: Callable, n_boot: int = 2000, seed: int = 0,
                          groups=None) -> tuple[float, float, float]:
    """metric(A) − metric(B): (nokta farkı, %2.5 alt, %97.5 üst). Her örneklemde iki modele aynı indeks kümesi."""
    y_true, pred_a, pred_b = np.asarray(y_true), np.asarray(pred_a), np.asarray(pred_b)
    rng = np.random.default_rng(seed)
    draw = _resampler(len(y_true), groups)
    vals = np.empty(n_boot)
    for i in range(n_boot):
        idx = draw(rng)
        vals[i] = metric(y_true[idx], pred_a[idx]) - metric(y_true[idx], pred_b[idx])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(metric(y_true, pred_a) - metric(y_true, pred_b)), float(lo), float(hi)


def roc_auc_ovr(y_true, probs: np.ndarray) -> dict:
    """Sınıf başına bire karşı hepsi ROC AUC (etiketler 0..3) ve makro ortalama."""
    y_true = np.asarray(y_true)
    per_class = [float(roc_auc_score((y_true == k).astype(int), probs[:, k])) for k in range(4)]
    return {"per_class": per_class, "macro": float(np.mean(per_class))}


def soft_vote(probs: list[np.ndarray]) -> np.ndarray:
    """Modellerin olasılık matrislerinin ortalaması."""
    return np.mean(np.stack(probs), axis=0)
