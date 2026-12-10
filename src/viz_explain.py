"""Açıklanabilirlik şekilleri: Grad-CAM ızgarası, CBAM uzamsal dikkat haritaları, PCA/t-SNE gömmeleri ve
hata galerisi.

Görüntüler önbellekteki gri PNG'lerdir (modelin gördüğü 224×224 girdi, 0–255); kontrast germe yapılmaz.
Isı haritaları HEATMAP_CMAP ("inferno") ile çizilir: koyu = düşük, sarı = yüksek.
"""
import math

import numpy as np

from src.viz_style import (CLASS_COLORS, CLASS_MARKERS, HEATMAP_CMAP, TEXT_PRIMARY, TEXT_SECONDARY,  # noqa: I001
                           plt, save_figure)  # viz_style pyplot'tan önce yüklenir (Agg arka ucu)
from matplotlib import colormaps  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from src.data.labels import CLASS_NAMES  # noqa: E402
from src.models.factory import DISPLAY_NAMES  # noqa: E402

WRONG_COLOR = "#c62828"   # yanlış tahmin başlığı (beyaz zeminde kontrast > 4.5:1); ayrıca "✗" ile işaretlenir
_PANEL_IN = 2.1           # görüntü paneli kenarı (inç)


def overlay_heatmap(gray_img, heatmap, alpha: float = 0.45) -> np.ndarray:
    """Gri görüntünün üzerine ısı haritası bindirir. Dönüş: H×W×3 RGB, [0, 1] float.

    gray_img: H×W uint8 (0–255) ya da [0, 1] float. heatmap: H×W, [0, 1] (dışı kırpılır).
    Sonuç = (1 − alpha) · gri + alpha · HEATMAP_CMAP(heatmap).
    """
    raw = np.asarray(gray_img)
    gray = raw.astype(np.float64) / 255.0 if np.issubdtype(raw.dtype, np.integer) else raw.astype(np.float64)
    heat = np.clip(np.nan_to_num(np.asarray(heatmap, dtype=np.float64)), 0.0, 1.0)
    if gray.shape != heat.shape:
        raise ValueError(f"Görüntü {gray.shape} ve ısı haritası {heat.shape} aynı boyutta olmalı")
    colored = colormaps[HEATMAP_CMAP](heat)[..., :3]
    return np.clip((1.0 - alpha) * np.repeat(gray[..., None], 3, axis=2) + alpha * colored, 0.0, 1.0)


def _image_axis(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _show_gray(ax, img) -> None:
    raw = np.asarray(img)
    vmax = 255 if np.issubdtype(raw.dtype, np.integer) else 1.0
    ax.imshow(raw, cmap="gray", vmin=0, vmax=vmax)
    _image_axis(ax)


def _row_label(row: dict) -> str:
    text = f"{CLASS_NAMES[row['true']]}\n{row['case_id']}"
    return text + (f"\n({row['note']})" if row.get("note") else "")


def _message_figure(text: str, out_path):
    """Çizilecek örnek yoksa boş şekil yerine açıklama yazan bir şekil (betik hiçbir durumda çökmez)."""
    fig, ax = plt.subplots(figsize=(6, 1.5))
    ax.axis("off")
    ax.text(0.5, 0.5, text, ha="center", va="center", color=TEXT_SECONDARY, transform=ax.transAxes)
    return save_figure(fig, out_path)


def _image_grid(rows: list[dict], headers: list[str], title: str, title_lines: int = 1):
    """Satır başına bir görüntü: ilk sütun orijinal (satır etiketiyle), diğerleri ısı haritası panelleri.

    title_lines: panel başlıklarının satır sayısı; sütun başlıkları bunun üstüne yerleştirilir.
    """
    n_rows, n_cols = len(rows), len(headers)
    row_in = _PANEL_IN + 0.2 + 0.15 * title_lines
    fig, axes = plt.subplots(n_rows, n_cols, squeeze=False, layout="constrained",
                             figsize=(_PANEL_IN * n_cols + 1.8, row_in * n_rows + 1.2))
    for r, row in enumerate(rows):
        _show_gray(axes[r, 0], row["image"])
        axes[r, 0].set_ylabel(_row_label(row), rotation=0, ha="right", va="center", labelpad=8,
                              fontsize=8, color=TEXT_PRIMARY)
    for j, header in enumerate(headers):
        axes[0, j].annotate(header, xy=(0.5, 1.0), xycoords="axes fraction", xytext=(0, 7 + 11 * title_lines),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=11, fontweight="bold", color=TEXT_PRIMARY)
    # Başlık sütun başlıklarının üstüne oturur (az satırlı şekillerde üst üste binmesin)
    head_pt = 7 + 11 * title_lines + 16
    fig.suptitle(title, fontsize=12, y=1.0 + head_pt / (fig.get_figheight() * 72), va="bottom")
    return fig, axes


def _colorbar(fig, axes, label: str) -> None:
    """Bütün ızgaranın altında tek renk çubuğu (yalnızca son satıra bağlanırsa o satırın panelleri kayar)."""
    sm = ScalarMappable(norm=Normalize(0, 1), cmap=HEATMAP_CMAP)
    cb = fig.colorbar(sm, ax=axes.ravel().tolist(), location="bottom", shrink=0.45, aspect=45, pad=0.02)
    cb.set_label(label, color=TEXT_SECONDARY)


def gradcam_title(scope: str = "") -> str:
    """Grad-CAM şekil başlığı; scope ör. " — Benign Mass (tohum 42)" başlığa eklenir."""
    return (f"Grad-CAM{scope}: modelin tahmin ettiği sınıf için önem haritası\n"
            "(panel başlığı = tahmin; kırmızı ✗ = yanlış tahmin)")


def cbam_title(scope: str = "") -> str:
    """CBAM şekil başlığı; scope ör. " — Benign Mass (tohum 42)" başlığa eklenir."""
    return (f"DenseNet121 + CBAM uzamsal dikkat haritaları{scope} (her dense bloktan sonra; "
            "56, 28, 14, 7 piksel → 224)\n(sabit 0–1 ölçeği: 0 = bastırılır, 1 = tam geçer; "
            "panel başlığı = haritanın ham aralığı)")


def plot_gradcam_grid(rows: list[dict], out_path, title: str | None = None):
    """Grad-CAM ızgarası: satırlar görüntüler; sütunlar "Orijinal" ve her model.

    Her satır bir dict:
      image:   H×W gri görüntü (uint8)
      case_id: str
      true:    gerçek sınıf (int)
      note:    satır etiketine eklenen kısa açıklama, ör. "üç model doğru" (isteğe bağlı)
      maps:    {model adı: H×W Grad-CAM haritası, [0, 1]}  (sütun sırası bu sözlüğün sırasıdır)
      preds:   {model adı: tahmin edilen sınıf (int)}; harita bu sınıf için hesaplanmıştır
    Panel başlığı tahmin edilen sınıftır; yanlış tahmin kırmızı ve "✗" ile işaretlenir.
    """
    if not rows:
        return _message_figure("Grad-CAM için seçim kurallarına uyan test görüntüsü bulunamadı.", out_path)
    models = list(rows[0]["maps"])
    fig, axes = _image_grid(rows, ["Orijinal"] + [DISPLAY_NAMES.get(m, m) for m in models],
                            title or gradcam_title(), title_lines=2)
    for r, row in enumerate(rows):
        for j, m in enumerate(models, start=1):
            ax = axes[r, j]
            ax.imshow(overlay_heatmap(row["image"], row["maps"][m]))
            _image_axis(ax)
            pred = int(row["preds"][m])
            wrong = pred != int(row["true"])
            # İki satır: en uzun sınıf adı kalın yazıldığında bile komşu panelin başlığına taşmaz
            ax.set_title(f"Tahmin:\n{CLASS_NAMES[pred]}" + (" ✗" if wrong else ""), fontsize=8,
                         color=WRONG_COLOR if wrong else TEXT_PRIMARY, fontweight="bold" if wrong else "normal")
    _colorbar(fig, axes, "Grad-CAM önemi (görüntü içinde en büyüğe göre, 0–1)")
    return save_figure(fig, out_path)


def plot_cbam_maps(rows: list[dict], out_path, title: str | None = None):
    """DenseNet121 + CBAM uzamsal dikkat haritaları: sütunlar "Orijinal", "CBAM 1" … "CBAM 4".

    Her satır bir dict: image, case_id, true, note (isteğe bağlı) — plot_gradcam_grid ile aynı — ve
      maps: 4 harita (cbam1..cbam4, H×W'ya büyütülmüş ham sigmoid değerleri).
    Ham sigmoid değerleri sabit 0–1 ölçeğiyle çizilir (germe yok): neredeyse düz bir harita (ör. 0.497–0.501)
    düz görünür, güçlü odak gibi okunmaz. Panel başlığı haritanın ham aralığını verir (ör. "0.421–0.613").
    """
    if not rows:
        return _message_figure("CBAM haritaları için seçim kurallarına uyan test görüntüsü bulunamadı.", out_path)
    n_maps = len(rows[0]["maps"])
    fig, axes = _image_grid(rows, ["Orijinal"] + [f"CBAM {i}" for i in range(1, n_maps + 1)],
                            title or cbam_title())
    for r, row in enumerate(rows):
        for j, mp in enumerate(row["maps"], start=1):
            mp = np.asarray(mp, dtype=np.float64)
            ax = axes[r, j]
            ax.imshow(overlay_heatmap(row["image"], mp))      # ham değer, sabit 0–1 ölçeği
            lo, hi = float(mp.min()), float(mp.max())
            _image_axis(ax)
            ax.set_title(f"{lo:.3f}–{hi:.3f}", fontsize=8, color=TEXT_PRIMARY)
    _colorbar(fig, axes, "Uzamsal dikkat (sigmoid)")
    return save_figure(fig, out_path)


def plot_embedding(embeddings: dict, labels, title: str, out_path):
    """Özellik uzayının 2 boyutlu gösterimi: model başına bir panel, noktalar gerçek sınıfa göre.

    embeddings: {model adı (iç ya da görünen): N×2 dizi}; labels: N gerçek sınıf (hepsinde aynı sıra).
    Renk CLASS_COLORS, işaret CLASS_MARKERS (kitle daire, kalsifikasyon üçgen); tek ortak lejant.
    """
    labels = np.asarray(labels).astype(int)
    n = len(embeddings)
    fig, axes = plt.subplots(1, n, figsize=(4.3 * n, 4.6), squeeze=False, layout="constrained")
    for ax, (name, emb) in zip(axes[0], embeddings.items()):
        emb = np.asarray(emb)
        for k in range(len(CLASS_NAMES)):
            pts = emb[labels == k]
            ax.scatter(pts[:, 0], pts[:, 1], s=14, c=CLASS_COLORS[k], marker=CLASS_MARKERS[k],
                       alpha=0.75, linewidths=0)
        ax.set_title(DISPLAY_NAMES.get(name, name))
        ax.set_xlabel("Bileşen 1")
        ax.set_ylabel("Bileşen 2")
    handles = [Line2D([], [], linestyle="", marker=CLASS_MARKERS[k], markersize=7, color=CLASS_COLORS[k],
                      label=f"{name} (n = {int((labels == k).sum())})") for k, name in enumerate(CLASS_NAMES)]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(CLASS_NAMES), title="Gerçek sınıf")
    fig.suptitle(title, fontsize=12)
    return save_figure(fig, out_path)


def plot_error_gallery(items: list[dict], out_path, title: str | None = None):
    """Yanlış sınıflandırılan görüntüler, 4 sütunlu ızgara (16 örnekte 4×4).

    Her öğe bir dict: image (H×W gri), case_id (str), true (gerçek sınıf), pred (tahmin edilen sınıf).
    Panel başlığı "Gerçek: … / Tahmin: …" (iki satır), altında case_id.
    """
    if not items:
        return _message_figure("Yanlış sınıflandırılan test görüntüsü yok.", out_path)
    n_cols = 4
    n_rows = math.ceil(len(items) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, squeeze=False, layout="constrained",
                             figsize=(_PANEL_IN * n_cols + 0.6, (_PANEL_IN + 0.75) * n_rows + 0.6))
    for ax in axes.flat[len(items):]:
        ax.axis("off")
    for ax, it in zip(axes.flat, items):
        _show_gray(ax, it["image"])
        ax.set_title(f"Gerçek: {CLASS_NAMES[int(it['true'])]}\nTahmin: {CLASS_NAMES[int(it['pred'])]}",
                     fontsize=8.5, color=TEXT_PRIMARY)
        ax.set_xlabel(it["case_id"], fontsize=7, color=TEXT_SECONDARY)
    fig.suptitle(title or "Hata galerisi: yanlış sınıflandırılan test görüntüleri", fontsize=12)
    return save_figure(fig, out_path)
