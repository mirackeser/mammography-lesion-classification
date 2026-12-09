import numpy as np
import pytest
import torch

from src.evaluate import (build_pdf_comparison_table, build_seed_summary_table, check_runs_complete,
                          compute_metrics, hierarchical_accuracy, per_class_table, predict)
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
