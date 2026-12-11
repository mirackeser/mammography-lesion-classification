"""Hasta bazlı, sınıf oranlarını koruyan %70/%15/%15 bölme (PDF §7).

Aynı hastanın bütün görüntüleri (mass ve calc kayıtları dahil) tek bir kümeye düşer.
Bölme sabit bir tohumla üretilir ve data/splits.csv olarak bir kez kaydedilir.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SPLITS = ("train", "val", "test")


def split_report(split_df: pd.DataFrame) -> dict:
    """Bölmenin hedeflere ne kadar uyduğunu ölçer (yüzde puan sapmaları ve hasta çakışması)."""
    n = len(split_df)
    overall = split_df["label"].value_counts(normalize=True).reindex(range(4), fill_value=0.0)
    targets = {"train": 0.70, "val": 0.15, "test": 0.15}
    sizes, shares = {}, {}
    for s in SPLITS:
        sub = split_df[split_df["split"] == s]
        sizes[s] = len(sub) / n if n else 0.0
        shares[s] = sub["label"].value_counts(normalize=True).reindex(range(4), fill_value=0.0).tolist()
    max_size_dev = max(abs(sizes[s] - targets[s]) for s in SPLITS) * 100
    max_class_dev = max(abs(shares[s][k] - overall[k]) for s in SPLITS for k in range(4)) * 100
    patients_per = split_df.groupby("patient_id")["split"].nunique()
    return {"sizes": sizes, "class_share": shares, "max_size_dev_pp": float(max_size_dev),
            "max_class_dev_pp": float(max_class_dev), "patient_overlap": int((patients_per > 1).sum())}


def assert_split_ok(report: dict, tol_pp: float = 2.0) -> None:
    """Kabul kriterleri: hasta çakışması 0, boyut ve sınıf payı sapmaları ≤ tol_pp."""
    assert report["patient_overlap"] == 0, f"Hasta çakışması var: {report['patient_overlap']}"
    assert report["max_size_dev_pp"] <= tol_pp, f"Küme boyutu sapması {report['max_size_dev_pp']:.2f} puan"
    assert report["max_class_dev_pp"] <= tol_pp, f"Sınıf payı sapması {report['max_class_dev_pp']:.2f} puan"


def make_patient_split(manifest: pd.DataFrame, ratios=(0.70, 0.15, 0.15), seed: int = 2026,
                       n_candidates: int = 50, n_folds: int = 20) -> pd.DataFrame:
    """StratifiedGroupKFold ile aday bölmeler üretir, hedeflere en yakın olanı seçer.

    Veri n_folds parçaya hasta gruplu ve sınıf katmanlı bölünür; ilk parçalar test,
    sonrakiler doğrulama, kalanlar eğitim olur. n_candidates farklı tohum denenir,
    en büyük sapması en küçük olan aday seçilir (eşitlikte ilk aday).
    """
    df = manifest[["case_id", "patient_id", "label"]].reset_index(drop=True)
    n_test, n_val = round(ratios[2] * n_folds), round(ratios[1] * n_folds)
    best, best_score = None, np.inf
    for k in range(n_candidates):
        sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed + k)
        fold = np.empty(len(df), dtype=int)
        for f, (_, idx) in enumerate(sgkf.split(np.zeros(len(df)), df["label"], groups=df["patient_id"])):
            fold[idx] = f
        split = np.where(fold < n_test, "test", np.where(fold < n_test + n_val, "val", "train"))
        cand = df.assign(split=split)
        r = split_report(cand)
        score = max(r["max_size_dev_pp"], r["max_class_dev_pp"])
        if score < best_score:
            best, best_score = cand, score
    return best


def limit_per_split(splits: pd.DataFrame, n: int, num_classes: int = 4) -> pd.DataFrame:
    """Duman testi için her kümeden en çok n örnek: her sınıftan ilk n // num_classes satır (özgün sıra korunur).

    splits.csv sınıfa göre sıralı olduğundan kümelerin ilk n satırı yalnızca kitle sınıflarını içerir ve sınıf
    ağırlıkları hesaplanamaz; sınıf başına seçim her sınıfın bulunmasını sağlar.
    """
    per_class = n // num_classes
    if per_class < 1:
        raise ValueError(f"limit ({n}) sınıf sayısından ({num_classes}) küçük olamaz")
    return splits.groupby(["split", "label"], group_keys=False, sort=False).head(per_class).sort_index()
