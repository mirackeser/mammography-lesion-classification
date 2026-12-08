"""Hasta bazlı bölmeyi üretir: python scripts/make_split.py [--config config.yaml]

Çıktılar: data/splits.csv, outputs/tables/split_counts.csv
Not: Sınıf ağırlıkları burada değil, eğitim betiğinde ve NB02'de hesaplanır.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402
from src.data.labels import CLASS_NAMES  # noqa: E402
from src.data.split import assert_split_ok, make_patient_split, split_report  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    cfg = load_config(ap.parse_args().config)
    d = cfg["data"]

    manifest = pd.read_csv(cfg["paths"]["manifest"])
    splits = make_patient_split(manifest, ratios=tuple(d["split_ratios"]), seed=d["split_seed"],
                                n_candidates=d["split_candidates"])
    report = split_report(splits)
    assert_split_ok(report, tol_pp=d["split_tolerance_pp"])
    splits.to_csv(cfg["paths"]["splits"], index=False)

    counts = pd.crosstab(splits["label"].map(dict(enumerate(CLASS_NAMES))), splits["split"],
                         margins=True, margins_name="Toplam")[["train", "val", "test", "Toplam"]]
    tables = Path(cfg["paths"]["tables_dir"])
    tables.mkdir(parents=True, exist_ok=True)
    counts.to_csv(tables / "split_counts.csv")

    print({s: f"%{100 * v:.2f}" for s, v in report["sizes"].items()})
    print(f"Hasta çakışması: {report['patient_overlap']} | boyut sapması: {report['max_size_dev_pp']:.2f} puan "
          f"| sınıf payı sapması: {report['max_class_dev_pp']:.2f} puan")
    print(counts.to_string())


if __name__ == "__main__":
    main()
