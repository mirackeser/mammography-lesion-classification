"""Ek analizler: McNemar, bootstrap güven aralığı, karmaşıklık tablosu, ROC/AUC ve topluluk (soft voting).

Hepsi ana tohumun (cfg["train"]["main_seed"]) tahmin dosyalarından üretilir. Ayrıca "en iyi nihai sistem"
seçimi için tables/selection_val.csv yazılır: üç model ve topluluğun DOĞRULAMA Accuracy ve Macro F1'i
(predictions_dir/val/). Test seti bu seçimde kullanılmaz.

Kullanım:
  python scripts/analyze_extras.py
  python scripts/analyze_extras.py --config config.yaml
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # MPS'te olmayan işlem olursa CPU'ya düş

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.complexity import checkpoint_size_mb, count_parameters, inference_ms_per_image  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data.labels import CLASS_NAMES  # noqa: E402
from src.evaluate import build_selection_table, compute_metrics  # noqa: E402
from src.models.factory import DISPLAY_NAMES, MODEL_NAMES, build_model_from_cfg  # noqa: E402
from src.stats import bootstrap_ci, mcnemar_test, paired_bootstrap_diff, roc_auc_ovr, soft_vote  # noqa: E402
from src.train import get_device  # noqa: E402
from src.viz_extras import plot_roc  # noqa: E402

PROB_COLS = ["p0", "p1", "p2", "p3"]
PAIRS = [("densenet121", "densenet121_cbam"), ("densenet121", "efficientnet_b0"),
         ("efficientnet_b0", "densenet121_cbam")]
ENSEMBLE_NAME = "Topluluk (soft voting)"
N_BOOT = 2000


def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, average="macro", labels=range(4), zero_division=0)


def load_aligned_predictions(pred_dir: Path, seed: int) -> dict[str, pd.DataFrame]:
    """Üç modelin tahminlerini case_id ile hizalar (iç birleştirme); kümeler farklıysa hata verir."""
    dfs = {m: pd.read_csv(pred_dir / f"{m}_seed{seed}.csv") for m in MODEL_NAMES}
    id_sets = {m: set(d["case_id"]) for m, d in dfs.items()}
    first = id_sets[MODEL_NAMES[0]]
    if any(s != first for s in id_sets.values()):
        raise ValueError("Modellerin tahmin dosyalarındaki case_id kümeleri aynı değil")
    order = dfs[MODEL_NAMES[0]]["case_id"]
    return {m: d.set_index("case_id").loc[order].reset_index() for m, d in dfs.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    seed = cfg["train"]["main_seed"]
    paths = cfg["paths"]
    tables, figures = Path(paths["tables_dir"]), Path(paths["figures_dir"])
    tables.mkdir(parents=True, exist_ok=True)

    preds = load_aligned_predictions(Path(paths["predictions_dir"]), seed)
    y_true = preds[MODEL_NAMES[0]]["y_true"].to_numpy()
    y_pred = {m: d["y_pred"].to_numpy() for m, d in preds.items()}
    probs = {m: d[PROB_COLS].to_numpy() for m, d in preds.items()}

    # 1) McNemar
    rows = []
    for ma, mb in PAIRS:
        r = mcnemar_test(y_true, y_pred[ma], y_pred[mb])
        rows.append([DISPLAY_NAMES[ma], DISPLAY_NAMES[mb], r["b"], r["c"], r["statistic"], r["p_value"], r["method"]])
    mcn = pd.DataFrame(rows, columns=["Model A", "Model B", "b", "c", "statistic", "p_value", "method"])
    mcn.to_csv(tables / "mcnemar.csv", index=False)

    # 2) Bootstrap güven aralıkları: hasta düzeyinde yeniden örnekleme (aynı hastanın görüntüleri birlikte)
    splits = pd.read_csv(paths["splits"])
    patient_of = splits.drop_duplicates("case_id").set_index("case_id")["patient_id"]
    groups = patient_of.loc[preds[MODEL_NAMES[0]]["case_id"]].to_numpy()
    resample_label = f"hasta (n={len(np.unique(groups))})"
    metrics = (("Accuracy", accuracy_score), ("Macro F1-Score", macro_f1))
    rows = []
    for m in MODEL_NAMES:
        for label, metric in metrics:
            point, lo, hi = bootstrap_ci(y_true, y_pred[m], metric, n_boot=N_BOOT, seed=0, groups=groups)
            rows.append([DISPLAY_NAMES[m], label, point, lo, hi, resample_label])
    boot = pd.DataFrame(rows, columns=["Model", "Metrik", "Değer", "Alt (%2.5)", "Üst (%97.5)",
                                       "Yeniden örnekleme"])
    boot.to_csv(tables / "bootstrap_ci.csv", index=False)

    # 2b) Eşleşmiş fark güven aralıkları (aynı hasta örneklemi iki modele birlikte uygulanır)
    rows = []
    for ma, mb in PAIRS:
        for label, metric in metrics:
            d, lo, hi = paired_bootstrap_diff(y_true, y_pred[ma], y_pred[mb], metric, n_boot=N_BOOT, seed=0,
                                              groups=groups)
            rows.append([DISPLAY_NAMES[ma], DISPLAY_NAMES[mb], label, d, lo, hi, "evet" if lo <= 0 <= hi else "hayır"])
    diff = pd.DataFrame(rows, columns=["Model A", "Model B", "Metrik", "Fark (A−B)", "Alt (%2.5)", "Üst (%97.5)",
                                       "0 aralıkta mı"])
    diff.to_csv(tables / "bootstrap_diff_ci.csv", index=False)

    # 3) Karmaşıklık
    device = get_device()
    rows = {}
    for m in MODEL_NAMES:
        run_dir = Path(paths["runs_dir"]) / f"{m}_seed{seed}"
        tt = json.loads((run_dir / "train_time.json").read_text())
        rows[DISPLAY_NAMES[m]] = [
            count_parameters(build_model_from_cfg(m, cfg, pretrained=False)),
            checkpoint_size_mb(run_dir / "best.pt"),
            inference_ms_per_image(build_model_from_cfg(m, cfg, pretrained=False), device,
                                   image_size=cfg["data"]["image_size"]),
            tt["total_s"] / 60,
            tt["sec_per_epoch"],
            device.type,
        ]
    cx = pd.DataFrame.from_dict(rows, orient="index", columns=[
        "Parametre sayısı", "Dosya boyutu (MB)", "Çıkarım süresi (ms/görüntü)",
        "Eğitim süresi (dk)", "Epoch başına süre (s)", "Cihaz"])
    cx.to_csv(tables / "complexity.csv")

    # 4) ROC / AUC
    rows = {}
    for m in MODEL_NAMES:
        r = roc_auc_ovr(y_true, probs[m])
        rows[DISPLAY_NAMES[m]] = r["per_class"] + [r["macro"]]
        plot_roc(y_true, probs[m], f"ROC eğrileri (bire karşı hepsi): {DISPLAY_NAMES[m]} (tohum {seed})", figures / f"roc_{m}.png")
    auc = pd.DataFrame.from_dict(rows, orient="index", columns=list(CLASS_NAMES) + ["Macro"])
    auc.to_csv(tables / "roc_auc.csv")

    # 5) Topluluk (soft voting)
    ens_pred = np.argmax(soft_vote([probs[m] for m in MODEL_NAMES]), axis=1)
    keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    rows = {}
    for name, pred in [(DISPLAY_NAMES[m], y_pred[m]) for m in MODEL_NAMES] + [(ENSEMBLE_NAME, ens_pred)]:
        met = compute_metrics(y_true, pred)
        rows[name] = [met[k] for k in keys]
    ens = pd.DataFrame.from_dict(rows, orient="index",
                                 columns=["Accuracy", "Macro Precision", "Macro Recall", "Macro F1-Score"]).round(4)
    ens.to_csv(tables / "ensemble.csv")

    # 6) "En iyi nihai sistem" seçimi: yalnızca doğrulama tahminleri (test seti kullanılmaz)
    val_preds = load_aligned_predictions(Path(paths["predictions_dir"]) / "val", seed)
    val_true = val_preds[MODEL_NAMES[0]]["y_true"].to_numpy()
    val_cands = {DISPLAY_NAMES[m]: d["y_pred"].to_numpy() for m, d in val_preds.items()}
    val_cands[ENSEMBLE_NAME] = np.argmax(soft_vote([d[PROB_COLS].to_numpy() for d in val_preds.values()]), axis=1)
    sel = build_selection_table(val_true, val_cands)
    sel.index.name = "Aday"
    sel.to_csv(tables / "selection_val.csv")
    best_val = sel["Macro F1-Score"].idxmax()

    print(f"Ek analizler tamamlandı (tohum {seed}, {len(y_true)} test örneği).")
    for _, r in mcn.iterrows():
        print(f"  McNemar {r['Model A']} - {r['Model B']}: b={r['b']}, c={r['c']}, p={r['p_value']:.4f} ({r['method']})")
    print(f"  Topluluk Accuracy {ens.loc[ENSEMBLE_NAME, 'Accuracy']:.4f}; "
          f"en iyi tek model {ens.iloc[:3]['Accuracy'].max():.4f}")
    print(f"  Bootstrap: {resample_label} düzeyinde, n_boot={N_BOOT}; "
          f"fark aralığı 0'ı içermeyen çift/metrik sayısı {int((diff['0 aralıkta mı'] == 'hayır').sum())}/{len(diff)}")
    print(f"  Doğrulama seçimi (selection_val.csv, {len(val_true)} örnek): en yüksek Macro F1 {best_val} "
          f"({sel.loc[best_val, 'Macro F1-Score']:.4f})")
    print(f"  Çıktılar: {tables} ve {figures}")


if __name__ == "__main__":
    main()
