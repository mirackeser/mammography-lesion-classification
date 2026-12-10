import numpy as np
import pandas as pd
import pytest

from src.data.labels import CLASS_NAMES
from src.evaluate import build_pdf_comparison_table, compute_metrics
from src.viz import (plot_confusion_matrix, plot_history, plot_history_overlay, plot_metric_bars,
                     plot_per_class_f1)

YT, YP = [0, 0, 1, 1, 2, 2, 3, 3], [0, 1, 1, 1, 2, 3, 3, 3]
NAMES = ("densenet121", "efficientnet_b0", "densenet121_cbam")


def _history(n=8, seed=0):
    r = np.random.default_rng(seed)
    return pd.DataFrame({"epoch": range(1, n + 1), "train_loss": np.linspace(1.4, .5, n),
                         "val_loss": np.linspace(1.4, .8, n) + r.random(n) * .05,
                         "train_acc": np.linspace(.3, .8, n), "val_acc": np.linspace(.3, .7, n),
                         "val_macro_f1": np.linspace(.2, .6, n), "lr": 1e-4, "epoch_time_s": 1.0})


def _ok(p):
    assert p.exists() and p.stat().st_size > 0


def test_plot_history(tmp_path):
    p = tmp_path / "h.png"
    plot_history(_history(), "DenseNet121", p)
    _ok(p)


def test_plot_history_overlay(tmp_path):
    p = tmp_path / "o.png"
    plot_history_overlay({"DenseNet121": _history(), "EfficientNetB0": _history(seed=1),
                          "DenseNet121 + CBAM": _history(seed=2)}, p)
    _ok(p)


@pytest.mark.parametrize("normalize", [True, False])
def test_plot_confusion_matrix(tmp_path, normalize):
    p = tmp_path / f"cm{normalize}.png"
    plot_confusion_matrix(compute_metrics(YT, YP)["confusion_matrix"], CLASS_NAMES, p, normalize)
    _ok(p)


def test_normalized_confusion_matrix_zero_row(tmp_path):
    cm = [[2, 0, 0, 0], [0, 0, 0, 0], [0, 1, 1, 0], [0, 0, 0, 3]]
    p = tmp_path / "z.png"
    plot_confusion_matrix(cm, CLASS_NAMES, p, normalize=True)
    _ok(p)


def test_plot_metric_bars(tmp_path):
    mets = {n: compute_metrics(YT, YP) for n in NAMES}
    p = tmp_path / "b.png"
    plot_metric_bars(build_pdf_comparison_table(mets, {n: 5.0 for n in NAMES}), p)
    _ok(p)


def test_plot_per_class_f1(tmp_path):
    p = tmp_path / "f.png"
    plot_per_class_f1({"DenseNet121": [.5, .6, .7, .8], "EfficientNetB0": [.4, .5, .6, .7],
                       "DenseNet121 + CBAM": [.6, .6, .6, .6]}, p)
    _ok(p)


# --- F1: başlıklar tohumu ve modeli söyler ---

@pytest.fixture
def figs(monkeypatch):
    """viz.save_figure'ı yakalar: çizim fonksiyonunun kurduğu şekli test edebilmek için."""
    import src.viz as v
    box = {}
    monkeypatch.setattr(v, "save_figure", lambda fig, out_path: box.setdefault("fig", fig) and out_path)
    return box


@pytest.mark.parametrize("normalize", [True, False])
def test_confusion_matrix_title_argument(tmp_path, figs, normalize):
    plot_confusion_matrix(compute_metrics(YT, YP)["confusion_matrix"], CLASS_NAMES, tmp_path / "c.png",
                          normalize, title="DenseNet121 — Karışıklık matrisi (tohum 42)")
    assert figs["fig"].axes[0].get_title() == "DenseNet121 — Karışıklık matrisi (tohum 42)"


def test_confusion_matrix_default_title_unchanged(tmp_path, figs):
    plot_confusion_matrix(compute_metrics(YT, YP)["confusion_matrix"], CLASS_NAMES, tmp_path / "c.png", False)
    assert figs["fig"].axes[0].get_title() == "Karışıklık matrisi (sayı)"


def test_metric_bars_and_per_class_f1_title_argument(tmp_path, figs):
    mets = {n: compute_metrics(YT, YP) for n in NAMES}
    plot_metric_bars(build_pdf_comparison_table(mets, {n: 5.0 for n in NAMES}), tmp_path / "b.png",
                     title="Test kümesi makro metrikleri (tohum 42)")
    assert figs["fig"].axes[0].get_title() == "Test kümesi makro metrikleri (tohum 42)"
    figs.clear()
    plot_per_class_f1({"DenseNet121": [.5, .6, .7, .8]}, tmp_path / "f.png", title="Sınıf bazlı F1-Score (tohum 42)")
    assert figs["fig"].axes[0].get_title() == "Sınıf bazlı F1-Score (tohum 42)"


def test_history_overlay_title_argument(tmp_path, figs):
    plot_history_overlay({"DenseNet121": _history()}, tmp_path / "o.png",
                         title="Modellerin doğrulama eğrileri (tohum 42)")
    assert figs["fig"]._suptitle.get_text() == "Modellerin doğrulama eğrileri (tohum 42)"
