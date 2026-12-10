import numpy as np
import pytest
import torch

from torch import nn
from torch.utils.data import DataLoader

from src.evaluate import (build_pdf_comparison_table, build_seed_runs_table, build_seed_summary_table,
                          build_selection_table, check_runs_complete, compute_metrics, hierarchical_accuracy,
                          per_class_table, predict)
from src.models.factory import build_model

YT, YP = [0, 0, 1, 1, 2, 2, 3, 3], [0, 1, 1, 1, 2, 3, 3, 3]


def test_compute_metrics_toy():
    m = compute_metrics(YT, YP)
    assert m["accuracy"] == 0.75 and m["recall"][0] == 0.5
    assert m["precision"][1] == pytest.approx(2 / 3) and m["confusion_matrix"][0][1] == 1


def test_metrics_when_class_never_predicted():
    m = compute_metrics([0, 1, 2, 3], [0, 1, 1, 3])
    assert m["precision"][2] == 0.0 and m["recall"][2] == 0.0 and np.array(m["confusion_matrix"]).shape == (4, 4)


def test_hierarchical_accuracy():
    assert hierarchical_accuracy([0, 1, 2, 3], [1, 0, 3, 2]) == {"lesion_type_acc": 1.0, "pathology_acc": 0.0}


def test_per_class_table():
    t = per_class_table(compute_metrics(YT, YP))
    assert list(t.columns) == ["Precision", "Recall", "F1-Score", "Support"]
    assert list(t.index)[0] == "Benign Mass" and t["Support"].sum() == 8


def test_pdf_comparison_table_labels_exact():
    mets = {n: compute_metrics(YT, YP) for n in ("densenet121", "efficientnet_b0", "densenet121_cbam")}
    t = build_pdf_comparison_table(mets, {n: 12.34 for n in mets})
    assert list(t.index) == ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1-Score", "Eğitim süresi"]
    assert list(t.columns) == ["DenseNet121", "EfficientNetB0", "DenseNet121 + CBAM"]
    assert t.loc["Accuracy", "DenseNet121"] == 0.75 and t.loc["Eğitim süresi", "EfficientNetB0"] == 12.3


def test_pdf_comparison_table_corner_label_and_csv_header(tmp_path):
    mets = {n: compute_metrics(YT, YP) for n in ("densenet121", "efficientnet_b0", "densenet121_cbam")}
    t = build_pdf_comparison_table(mets, {n: 12.34 for n in mets})
    assert t.index.name == "Performans Ölçütü"
    assert "Eğitim süresi" in list(t.index)            # satır etiketi aynen kalır (birim raporda)
    p = tmp_path / "t.csv"
    t.to_csv(p, encoding="utf-8")
    assert p.read_text(encoding="utf-8").splitlines()[0] == \
        "Performans Ölçütü,DenseNet121,EfficientNetB0,DenseNet121 + CBAM"


def test_seed_runs_table_rows_mean_and_std():
    rng = np.random.default_rng(0)
    keys = ("accuracy", "macro_precision", "macro_recall", "macro_f1")
    models, seeds = ["densenet121", "densenet121_cbam"], [42, 43, 44]
    runs = {(n, s): {k: float(rng.random()) for k in keys} for n in models for s in seeds}
    t = build_seed_runs_table(runs, models, seeds)
    assert list(t.columns) == ["Model", "Tohum", "Accuracy", "Macro Precision", "Macro Recall", "Macro F1-Score"]
    assert len(t) == 2 * (3 + 2)                                   # model başına 3 tohum + Ortalama + Std
    row = t[(t["Model"] == "DenseNet121 + CBAM") & (t["Tohum"] == 43)].iloc[0]
    assert row["Accuracy"] == round(runs[("densenet121_cbam", 43)]["accuracy"], 4)
    assert row["Macro F1-Score"] == round(runs[("densenet121_cbam", 43)]["macro_f1"], 4)
    sub = t[t["Model"] == "DenseNet121"]
    assert list(sub["Tohum"]) == [42, 43, 44, "Ortalama", "Std (ddof=1)"]
    acc = np.array([runs[("densenet121", s)]["accuracy"] for s in seeds])
    assert sub.iloc[3]["Accuracy"] == round(acc.mean(), 4)
    assert sub.iloc[4]["Accuracy"] == round(acc.std(ddof=1), 4)


def test_seed_summary_mean_std():
    runs = {("densenet121", 42): {"accuracy": 0.6, "macro_precision": .5, "macro_recall": .5, "macro_f1": .5},
            ("densenet121", 43): {"accuracy": 0.8, "macro_precision": .5, "macro_recall": .5, "macro_f1": .5}}
    t = build_seed_summary_table(runs)
    assert t.loc["DenseNet121", "Accuracy mean"] == pytest.approx(0.7)
    assert t.loc["DenseNet121", "Accuracy std"] == pytest.approx(0.141421, abs=1e-5)
    assert "Macro F1-Score std" in t.columns


def test_check_runs_complete(tmp_path):
    (tmp_path / "densenet121_seed42").mkdir()
    for f in ("best.pt", "train_time.json"):
        (tmp_path / "densenet121_seed42" / f).touch()
    assert check_runs_complete(tmp_path, ["densenet121"], [42, 43]) == ["densenet121_seed43"]


def test_predict_columns(tiny_eval_loader):
    df = predict(build_model("densenet121", pretrained=False).eval(), tiny_eval_loader, torch.device("cpu"))
    assert list(df.columns) == ["case_id", "y_true", "y_pred", "p0", "p1", "p2", "p3"]
    assert list(df["case_id"]) == ["c0", "c1", "c2", "c3"] and list(df["y_true"]) == [0, 1, 2, 3]
    assert np.allclose(df[["p0", "p1", "p2", "p3"]].sum(axis=1), 1)


def test_predict_case_id_count_mismatch(tiny_eval_loader):
    tiny_eval_loader.dataset.case_ids = ["c0"]
    with pytest.raises(ValueError):
        predict(build_model("densenet121", pretrained=False), tiny_eval_loader, torch.device("cpu"))


class _TensorDS(torch.utils.data.Dataset):
    """Verilen girdi tensörleri; case_ids özelliği taşır (predict bunu bekler)."""

    def __init__(self, x: torch.Tensor):
        self.x, self.labels = x, [i % 4 for i in range(len(x))]
        self.case_ids = [f"t{i}" for i in range(len(x))]

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.labels[i]


def _loader(x: torch.Tensor) -> DataLoader:
    return DataLoader(_TensorDS(x), batch_size=3, shuffle=False, num_workers=0)


class _EdgeColumns(nn.Module):
    """Sol ve sağ kenar sütunlarına farklı bakan (yatay çevirmeye asimetrik) model."""

    def forward(self, x):
        left, right = x[..., 0].mean(dim=(1, 2)), x[..., -1].mean(dim=(1, 2))
        return torch.stack([left, right, left - right, torch.zeros_like(left)], dim=1)


class _FirstColumnMean(nn.Module):
    """Logit = [ilk sütunun ortalaması, 0, 0, 0]."""

    def forward(self, x):
        m = x[..., 0].mean(dim=(1, 2))
        return torch.stack([m, *[torch.zeros_like(m)] * 3], dim=1)


PCOLS = ["p0", "p1", "p2", "p3"]


def test_predict_tta_probs_sum_to_one_and_symmetric():
    torch.manual_seed(0)
    half = torch.randn(5, 3, 32, 32)
    sym = half + torch.flip(half, dims=[-1])                          # yatay çevirmeye simetrik girdi
    net = build_model("densenet121", pretrained=False).eval()
    plain, tta = (predict(net, _loader(sym), torch.device("cpu"), tta=t) for t in (False, True))
    assert np.allclose(plain[PCOLS], tta[PCOLS], atol=1e-6)

    asym = torch.randn(5, 3, 32, 32)
    plain, tta = (predict(_EdgeColumns(), _loader(asym), torch.device("cpu"), tta=t) for t in (False, True))
    assert not np.allclose(plain[PCOLS], tta[PCOLS], atol=1e-3)
    for df in (plain, tta):
        assert np.allclose(df[PCOLS].sum(axis=1), 1, atol=1e-6)
        assert (df["y_pred"] == df[PCOLS].to_numpy().argmax(1)).all()


def test_predict_tta_flips_width_axis():
    a, b = 2.0, -1.0
    x = torch.zeros(2, 3, 8, 6)                                       # H ≠ W: yükseklik ekseniyle karışmaz
    x[..., 0], x[..., -1] = a, b
    df = predict(_FirstColumnMean(), _loader(x), torch.device("cpu"), tta=True)
    p0 = lambda m: float(torch.softmax(torch.tensor([m, 0.0, 0.0, 0.0]), 0)[0])
    assert np.allclose(df["p0"], (p0(a) + p0(b)) / 2, atol=1e-6)      # ilk sütun + (çevrilmiş) son sütun
    assert not np.isclose(p0(a), (p0(a) + p0(b)) / 2)


def test_selection_table_accuracy_and_macro_f1():
    t = build_selection_table(YT, {"A": YP, "B": YT})
    assert list(t.columns) == ["Accuracy", "Macro F1-Score"] and list(t.index) == ["A", "B"]
    assert t.loc["A", "Accuracy"] == 0.75 and t.loc["A", "Macro F1-Score"] == pytest.approx(compute_metrics(YT, YP)["macro_f1"])
    assert t.loc["B", "Macro F1-Score"] == 1.0
