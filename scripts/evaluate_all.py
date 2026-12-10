"""Eğitilmiş bütün koşuları test kümesinde değerlendirir; PDF tablolarını ve temel grafikleri üretir.

Doğrulama tahminleri de predictions_dir/val/<koşu>.csv dosyalarına yazılır ("en iyi nihai sistem" seçimi
yalnızca doğrulama setiyle yapılır). eval.tta config'te true ise tahminler TTA (yatay ayna) ile alınır.

Kullanım:
  python scripts/evaluate_all.py
  python scripts/evaluate_all.py --config config.yaml
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # MPS'te olmayan işlem olursa CPU'ya düş

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402
from src.data.dataset import make_loaders  # noqa: E402
from src.data.labels import CLASS_NAMES  # noqa: E402
from src.evaluate import (build_pdf_comparison_table, build_seed_runs_table, build_seed_summary_table,  # noqa: E402
                          check_runs_complete, compute_metrics, hierarchical_accuracy, per_class_table, predict)
from src.models.factory import DISPLAY_NAMES, build_model_from_cfg  # noqa: E402
from src.train import get_device  # noqa: E402
from src.viz import (plot_confusion_matrix, plot_history, plot_history_overlay, plot_metric_bars,  # noqa: E402
                     plot_per_class_f1)
from src.viz_style import color_for_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()

    cfg = load_config(a.config)
    paths = cfg["paths"]
    models, seeds, main_seed = list(cfg["models"]), list(cfg["train"]["seeds"]), cfg["train"]["main_seed"]
    runs_dir, pred_dir = Path(paths["runs_dir"]), Path(paths["predictions_dir"])
    tables_dir, figures_dir = Path(paths["tables_dir"]), Path(paths["figures_dir"])

    missing = check_runs_complete(runs_dir, models, seeds)
    if missing:
        sys.exit(f"HATA: şu koşular eksik (best.pt ya da train_time.json yok): {', '.join(missing)}. "
                 f"Önce eğitimi tamamlayın (python scripts/run_all.py).")

    val_pred_dir = pred_dir / "val"
    for d in (pred_dir, val_pred_dir, tables_dir, figures_dir):
        d.mkdir(parents=True, exist_ok=True)

    device = get_device()
    tta = bool(cfg.get("eval", {}).get("tta", False))
    splits = pd.read_csv(paths["splits"])
    metrics_by_run: dict = {}
    for seed in seeds:
        loaders = make_loaders(splits, Path(paths["processed_dir"]), cfg, seed)
        for name in models:
            run = f"{name}_seed{seed}"
            print(f"Değerlendiriliyor: {run} ({device}, TTA {'açık' if tta else 'kapalı'})")
            model = build_model_from_cfg(name, cfg, pretrained=False)
            model.load_state_dict(torch.load(runs_dir / run / "best.pt", map_location=device))
            predict(model, loaders["val"], device, tta=tta).to_csv(val_pred_dir / f"{run}.csv", index=False)
            df = predict(model, loaders["test"], device, tta=tta)
            df.to_csv(pred_dir / f"{run}.csv", index=False)
            m = compute_metrics(df["y_true"], df["y_pred"], cfg["data"]["num_classes"])
            (tables_dir / f"metrics_{run}.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
            metrics_by_run[(name, seed)] = m

    # Ana tohum: model başına tablo ve şekiller
    main_metrics = {n: metrics_by_run[(n, main_seed)] for n in models}
    histories, hier, minutes = {}, {}, {}
    for n in models:
        run = f"{n}_seed{main_seed}"
        per_class_table(main_metrics[n]).to_csv(tables_dir / f"per_class_{n}.csv", encoding="utf-8")
        hist = pd.read_csv(runs_dir / run / "history.csv")
        histories[DISPLAY_NAMES[n]] = hist
        plot_history(hist, f"{DISPLAY_NAMES[n]} eğitim eğrileri (tohum {main_seed})", figures_dir / f"history_{n}.png",
                     color=color_for_model(n))
        cm = main_metrics[n]["confusion_matrix"]
        plot_confusion_matrix(cm, CLASS_NAMES, figures_dir / f"cm_{n}_counts.png", normalize=False,
                              title=f"{DISPLAY_NAMES[n]} — Karışıklık matrisi (sayı) (tohum {main_seed})")
        plot_confusion_matrix(cm, CLASS_NAMES, figures_dir / f"cm_{n}_normalized.png", normalize=True,
                              title=f"{DISPLAY_NAMES[n]} — Karışıklık matrisi (satır normalize) (tohum {main_seed})")
        pred = pd.read_csv(pred_dir / f"{run}.csv")
        h = hierarchical_accuracy(pred["y_true"], pred["y_pred"])
        hier[DISPLAY_NAMES[n]] = {"Accuracy": main_metrics[n]["accuracy"],
                                  "Lezyon tipi doğruluğu": h["lesion_type_acc"],
                                  "Patoloji doğruluğu": h["pathology_acc"]}
        total_s = json.loads((runs_dir / run / "train_time.json").read_text(encoding="utf-8"))["total_s"]
        minutes[n] = total_s / 60

    # Ortak çıktılar
    plot_history_overlay(histories, figures_dir / "history_all_models.png",
                         title=f"Modellerin doğrulama eğrileri (tohum {main_seed})")
    table = build_pdf_comparison_table(main_metrics, minutes)
    table.to_csv(tables_dir / "pdf_comparison_table.csv", encoding="utf-8")
    build_seed_summary_table(metrics_by_run).to_csv(tables_dir / "seed_summary.csv", encoding="utf-8")
    build_seed_runs_table(metrics_by_run, models, seeds).to_csv(tables_dir / "seed_runs.csv", index=False,
                                                                encoding="utf-8")
    pd.DataFrame.from_dict(hier, orient="index").to_csv(tables_dir / "hierarchical_accuracy.csv",
                                                        encoding="utf-8")
    plot_metric_bars(table, figures_dir / "macro_metrics_bars.png",
                     title=f"Test kümesi makro metrikleri (tohum {main_seed})")
    plot_per_class_f1({DISPLAY_NAMES[n]: main_metrics[n]["f1"] for n in models},
                      figures_dir / "per_class_f1.png", title=f"Sınıf bazlı F1-Score (tohum {main_seed})")

    print(f"\nPDF karşılaştırma tablosu (ana tohum {main_seed}):")
    print(table.to_string())
    print(f"\nTablolar: {tables_dir}\nŞekiller: {figures_dir}\nTahminler: {pred_dir} (doğrulama: {val_pred_dir})")


if __name__ == "__main__":
    main()
