import matplotlib.pyplot as plt

from src.models.factory import DISPLAY_NAMES, MODEL_NAMES
from src.viz_style import CLASS_COLORS, CLASS_MARKERS, MODEL_COLORS, color_for_model, save_figure


def test_model_colors_cover_every_model():
    assert set(MODEL_COLORS) == set(MODEL_NAMES)
    assert len(set(MODEL_COLORS.values())) == 3


def test_color_for_model_accepts_internal_and_display_names():
    for name in MODEL_NAMES:
        assert color_for_model(name) == MODEL_COLORS[name]
        assert color_for_model(DISPLAY_NAMES[name]) == MODEL_COLORS[name]


def test_class_encodings_have_four_entries():
    assert len(CLASS_COLORS) == 4 and len(set(CLASS_COLORS)) == 4 and len(CLASS_MARKERS) == 4


def test_save_figure_writes_png_and_closes(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    out = save_figure(fig, tmp_path / "alt" / "x.png")
    assert out.exists() and out.stat().st_size > 0
    assert not plt.fignum_exists(fig.number)
