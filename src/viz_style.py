"""Ortak grafik stili.

src/viz.py, src/viz_extras.py ve src/viz_explain.py aynı renkleri ve aynı kaydetme
ayarını buradan alır; böylece rapordaki bütün şekiller tek bir sistem gibi görünür.
Renkler dataviz doğrulayıcısından açık zemin (#ffffff) için geçirildi:
- Model renkleri (3 renk): bütün çiftlerde CVD ΔE ≥ 12.6, normal görüş ΔE ≥ 23.0.
- Sınıf renkleri (4 renk): bütün çiftlerde CVD ΔE ≥ 10.2, normal görüş ΔE ≥ 21.8.
Turuncu ve aqua beyaz zeminde 3:1'in altında kalır; bu yüzden çizgi/çubuklarda
lejant ya da doğrudan etiket her zaman bulunur.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # ekransız ortam (testler, arka plan koşuları)
import matplotlib.pyplot as plt  # noqa: E402

from src.models.factory import DISPLAY_NAMES  # noqa: E402

DPI = 150

MODEL_COLORS = {
    "densenet121": "#257de0",        # mavi
    "efficientnet_b0": "#f47230",    # turuncu
    "densenet121_cbam": "#00b894",   # aqua
}

# Sınıf sırası CLASS_NAMES ile aynı: 0 Benign Mass, 1 Malignant Mass, 2 Benign Calc., 3 Malignant Calc.
CLASS_COLORS = ["#257de0", "#ec4647", "#00b894", "#f2a600"]
# Saçılım grafiklerinde ikincil kodlama: kitle daire, kalsifikasyon üçgen
CLASS_MARKERS = ["o", "o", "^", "^"]

SEQUENTIAL_CMAP = "Blues"     # confusion matrix gibi büyüklük gösterimleri (tek renk tonu)
HEATMAP_CMAP = "inferno"      # Grad-CAM / CBAM ısı haritaları (algısal olarak düzgün; jet kullanılmaz)

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e6e6e6"

_DISPLAY_TO_NAME = {v: k for k, v in DISPLAY_NAMES.items()}

plt.rcParams.update({
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.edgecolor": TEXT_SECONDARY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID_COLOR,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "text.color": TEXT_PRIMARY,
    "lines.linewidth": 2.0,
    "legend.frameon": False,
})


def color_for_model(name: str) -> str:
    """İç adı (densenet121) ya da görünen adı (DenseNet121) kabul eder."""
    return MODEL_COLORS[_DISPLAY_TO_NAME.get(name, name)]


def save_figure(fig, out_path) -> Path:
    """Şekli PNG olarak (dpi 150, beyaz zemin) yazar, klasörü oluşturur ve şekli kapatır."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out
