import numpy as np

from src.viz_extras import plot_roc


def test_plot_roc_writes_png(tmp_path):
    out = tmp_path / "f" / "roc.png"
    probs = np.vstack([np.eye(4), np.eye(4)]) * 0.7 + 0.075
    plot_roc([0, 1, 2, 3, 0, 1, 2, 3], probs, "Deneme", out)
    assert out.exists() and out.stat().st_size > 0
