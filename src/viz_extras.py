"""Ek analiz şekilleri: bire karşı hepsi ROC eğrileri."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from src.viz_style import CLASS_COLORS, TEXT_SECONDARY, plt, save_figure  # noqa: I001  (viz_style pyplot'tan önce yüklenir)
from src.data.labels import CLASS_NAMES


def plot_roc(y_true, probs, title: str, out_path):
    """Dört sınıf için bire karşı hepsi ROC eğrileri; lejantta AUC değerleri."""
    y_true = np.asarray(y_true)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    for k, name in enumerate(CLASS_NAMES):
        y_bin = (y_true == k).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, probs[:, k])
        auc = roc_auc_score(y_bin, probs[:, k])
        ax.plot(fpr, tpr, color=CLASS_COLORS[k], label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color=TEXT_SECONDARY, linewidth=1.0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("Yanlış pozitif oranı")
    ax.set_ylabel("Doğru pozitif oranı")
    ax.set_title(title)
    ax.legend(loc="lower right")
    return save_figure(fig, out_path)
