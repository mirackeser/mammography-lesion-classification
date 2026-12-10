"""Test kümesi tahminleri, metrikler ve PDF tabloları."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.data.labels import CLASS_NAMES
from src.models.factory import DISPLAY_NAMES, MODEL_NAMES, predict_proba

PDF_METRIC_ROWS = {"Accuracy": "accuracy", "Macro Precision": "macro_precision",
                   "Macro Recall": "macro_recall", "Macro F1-Score": "macro_f1"}
TIME_ROW = "Eğitim süresi"
CORNER_LABEL = "Performans Ölçütü"


@torch.no_grad()
def predict(model, loader, device, tta: bool = False) -> pd.DataFrame:
    """Yükleyicideki her örnek için gerçek etiket, tahmin ve sınıf olasılıklarını döndürür.

    tta=True: görüntünün ve yatay ayna görüntüsünün (genişlik ekseni, son eksen) softmax olasılıklarının
    ortalaması. İki olasılık vektörünün ortalaması olduğundan satır toplamı yine 1'dir.
    """
    model.to(device).eval()
    ys, probs = [], []
    for x, y in loader:
        x = x.to(device)
        p = predict_proba(model(x))
        if tta:
            p = (p + predict_proba(model(torch.flip(x, dims=[-1])))) / 2
        probs.append(p.cpu().numpy())
        ys.append(np.asarray(y))
    probs = np.concatenate(probs)
    y_true = np.concatenate(ys)
    case_ids = list(loader.dataset.case_ids)
    if len(case_ids) != len(probs):
        raise ValueError(f"case_id sayısı ({len(case_ids)}) tahmin sayısından ({len(probs)}) farklı")
    df = pd.DataFrame({"case_id": case_ids, "y_true": y_true.astype(int), "y_pred": probs.argmax(1)})
    for k in range(probs.shape[1]):
        df[f"p{k}"] = probs[:, k]
    return df


def compute_metrics(y_true, y_pred, num_classes: int = 4) -> dict:
    """Doğruluk, sınıf bazlı ve makro metrikler, karışıklık matrisi (JSON'a yazılabilir)."""
    labels = list(range(num_classes))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    wf = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted",
                                         zero_division=0)[2]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": p.tolist(), "recall": r.tolist(), "f1": f.tolist(), "support": [int(v) for v in s],
        "macro_precision": float(p.mean()), "macro_recall": float(r.mean()), "macro_f1": float(f.mean()),
        "weighted_f1": float(wf),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def hierarchical_accuracy(y_true, y_pred) -> dict:
    """Lezyon tipi (kitle/kalsifikasyon = etiket // 2) ve patoloji (iyi/kötü = etiket % 2) doğruluğu."""
    t, p = np.asarray(y_true), np.asarray(y_pred)
    return {"lesion_type_acc": float(np.mean(t // 2 == p // 2)), "pathology_acc": float(np.mean(t % 2 == p % 2))}


def per_class_table(metrics: dict) -> pd.DataFrame:
    return pd.DataFrame({"Precision": metrics["precision"], "Recall": metrics["recall"],
                         "F1-Score": metrics["f1"], "Support": metrics["support"]}, index=list(CLASS_NAMES))


def build_pdf_comparison_table(metrics: dict, train_minutes: dict) -> pd.DataFrame:
    """PDF'in istediği tablo; anahtarlar iç model adlarıdır."""
    data = {}
    for n in (n for n in MODEL_NAMES if n in metrics):
        col = [round(metrics[n][key], 4) for key in PDF_METRIC_ROWS.values()]
        col.append(round(train_minutes[n], 1))
        data[DISPLAY_NAMES[n]] = col
    table = pd.DataFrame(data, index=[*PDF_METRIC_ROWS, TIME_ROW])
    table.index.name = CORNER_LABEL          # CSV başlığı: "Performans Ölçütü,DenseNet121,..."
    return table


def build_seed_summary_table(metrics_by_run: dict) -> pd.DataFrame:
    """Model başına tohumlar üzerinden ortalama ve standart sapma (ddof=1)."""
    rows = {}
    for n in MODEL_NAMES:
        runs = [m for (name, _), m in metrics_by_run.items() if name == n]
        if not runs:
            continue
        row = {}
        for label, key in PDF_METRIC_ROWS.items():
            v = np.array([m[key] for m in runs], dtype=float)
            row[f"{label} mean"] = float(v.mean())
            row[f"{label} std"] = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        rows[DISPLAY_NAMES[n]] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def build_seed_runs_table(metrics_by_run: dict, models: list[str], seeds: list[int]) -> pd.DataFrame:
    """Her (model, tohum) için bir satır; model başına ardından "Ortalama" ve "Std (ddof=1)" satırları (4 ondalık)."""
    rows = []
    for n in models:
        vals = []
        for s in seeds:
            m = metrics_by_run[(n, s)]
            v = [float(m[key]) for key in PDF_METRIC_ROWS.values()]
            vals.append(v)
            rows.append([DISPLAY_NAMES[n], s, *v])
        arr = np.array(vals, dtype=float)
        std = arr.std(axis=0, ddof=1) if len(arr) > 1 else np.full(arr.shape[1], np.nan)
        rows.append([DISPLAY_NAMES[n], "Ortalama", *arr.mean(axis=0)])
        rows.append([DISPLAY_NAMES[n], "Std (ddof=1)", *std])
    return pd.DataFrame(rows, columns=["Model", "Tohum", *PDF_METRIC_ROWS]).round(4)


def build_selection_table(y_true, y_pred_by_name: dict) -> pd.DataFrame:
    """"En iyi nihai sistem" seçimi için aday başına Accuracy ve Macro F1 (doğrulama tahminleriyle kullanılır)."""
    rows = {}
    for name, y_pred in y_pred_by_name.items():
        m = compute_metrics(y_true, y_pred)
        rows[name] = [m["accuracy"], m["macro_f1"]]
    return pd.DataFrame.from_dict(rows, orient="index", columns=["Accuracy", "Macro F1-Score"])


def check_runs_complete(runs_dir: Path, models: list, seeds: list) -> list:
    """best.pt ya da train_time.json eksik olan koşuların adlarını döndürür."""
    missing = []
    for n in models:
        for s in seeds:
            d = Path(runs_dir) / f"{n}_seed{s}"
            if not ((d / "best.pt").exists() and (d / "train_time.json").exists()):
                missing.append(f"{n}_seed{s}")
    return missing
