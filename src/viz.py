"""Eğitim eğrileri, karışıklık matrisleri ve karşılaştırma grafikleri."""
import numpy as np

from src.viz_style import SEQUENTIAL_CMAP, TEXT_PRIMARY, TEXT_SECONDARY, color_for_model, save_figure
import matplotlib.pyplot as plt  # noqa: E402  (viz_style Agg arka ucunu önce ayarlar)

from src.data.labels import CLASS_NAMES  # noqa: E402

_METRIC_ROWS = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1-Score"]


def plot_history(history, title: str, out_path, color: str | None = None):
    """Kayıp ve doğruluk eğrileri (eğitim düz, doğrulama kesikli); en iyi epoch (min val_loss) dikey çizgi."""
    color = color or color_for_model("densenet121")
    best = int(history.loc[history["val_loss"].idxmin(), "epoch"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (tr, va, name) in zip(axes, [("train_loss", "val_loss", "Kayıp"),
                                         ("train_acc", "val_acc", "Doğruluk")]):
        ax.plot(history["epoch"], history[tr], color=color, linestyle="-", label="Eğitim")
        ax.plot(history["epoch"], history[va], color=color, linestyle="--", label="Doğrulama")
        ax.axvline(best, color=TEXT_SECONDARY, linestyle=":", label=f"En iyi epoch ({best})")
        ax.set_title(name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(name)
        ax.legend()
    fig.suptitle(title)
    return save_figure(fig, out_path)


def plot_history_overlay(histories: dict, out_path, title: str = "Modellerin doğrulama eğrileri"):
    """Modellerin doğrulama kaybı ve doğruluğu tek şekilde (anahtarlar görünen adlardır)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (col, name) in zip(axes, [("val_loss", "Doğrulama kaybı"), ("val_acc", "Doğrulama doğruluğu")]):
        for model, h in histories.items():
            ax.plot(h["epoch"], h[col], color=color_for_model(model), label=model)
        ax.set_title(name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(name)
        ax.legend()
    fig.suptitle(title)
    return save_figure(fig, out_path)


def plot_confusion_matrix(cm, class_names, out_path, normalize: bool, title: str | None = None):
    """normalize=True: satır normalize (satır toplamı 1; desteği 0 olan satır 0 kalır).

    title verilmezse varsayılan başlık kullanılır (model adı ve tohum çağıran tarafından yazılır)."""
    cm = np.asarray(cm, dtype=float)
    if normalize:
        sums = cm.sum(axis=1, keepdims=True)
        shown = np.divide(cm, sums, out=np.zeros_like(cm), where=sums > 0)
    else:
        shown = cm
    vmax = 1.0 if normalize else max(shown.max(), 1.0)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(shown, cmap=SEQUENTIAL_CMAP, vmin=0, vmax=vmax)
    ax.grid(False)
    for i in range(shown.shape[0]):
        for j in range(shown.shape[1]):
            txt = f"{shown[i, j]:.2f}" if normalize else f"{int(shown[i, j])}"
            ax.text(j, i, txt, ha="center", va="center",
                    color="white" if shown[i, j] > 0.55 * vmax else TEXT_PRIMARY)
    ax.set_xticks(range(len(class_names)), class_names, rotation=30, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Tahmin edilen sınıf")
    ax.set_ylabel("Gerçek sınıf")
    ax.set_title(title or ("Karışıklık matrisi (satır normalize)" if normalize else "Karışıklık matrisi (sayı)"))
    fig.colorbar(im, ax=ax, fraction=0.046)
    return save_figure(fig, out_path)


def _grouped_bars(ax, groups, series: dict, value_fmt: str | None):
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(groups))
    for k, (model, vals) in enumerate(series.items()):
        bars = ax.bar(x + (k - (n - 1) / 2) * width, vals, width, color=color_for_model(model), label=model)
        if value_fmt:
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, format(v, value_fmt), ha="center",
                        va="bottom", fontsize=8, color=TEXT_PRIMARY)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="x", visible=False)
    # Lejant eksenin dışında: çubuk ve değer etiketleriyle çakışmaz
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=n)


def plot_metric_bars(table, out_path, title: str = "Test kümesi makro metrikleri"):
    """Dört makro metrik için model karşılaştırması (eğitim süresi satırı ayrı ölçek olduğundan çizilmez)."""
    sub = table.loc[_METRIC_ROWS]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    _grouped_bars(ax, _METRIC_ROWS, {c: sub[c].tolist() for c in sub.columns}, ".3f")
    ax.set_ylabel("Değer")
    ax.set_title(title)
    return save_figure(fig, out_path)


def plot_per_class_f1(f1_by_model: dict, out_path, title: str = "Sınıf bazlı F1-Score"):
    """Sınıf bazlı F1 değerleri (anahtarlar görünen model adlarıdır)."""
    fig, ax = plt.subplots(figsize=(9, 4.8))
    _grouped_bars(ax, list(CLASS_NAMES), f1_by_model, None)
    ax.set_ylabel("F1-Score")
    ax.set_title(title)
    return save_figure(fig, out_path)
