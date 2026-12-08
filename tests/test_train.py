import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.models.factory import build_model
from src.train import HISTORY_COLUMNS, EarlyStopping, compute_class_weights, get_device, train_one_run


def test_class_weights_formula():
    assert torch.allclose(compute_class_weights([0, 0, 0, 1, 2, 3], 4), torch.tensor([0.5, 1.5, 1.5, 1.5]))
    with pytest.raises(ValueError):
        compute_class_weights([0, 1, 2], 4)


def first_stop(es, losses):
    return next((e for e, l in enumerate(losses, 1) if es.step(e, l)), None)


def test_early_stopping_waits_for_min_epochs():
    es = EarlyStopping(10, 30)
    assert first_stop(es, [1.0, 0.9, 0.8, 0.7, 0.6] + [0.7] * 45) == 30 and es.best_epoch == 5


def test_early_stopping_patience_after_min_epochs():
    es = EarlyStopping(10, 30)
    losses = [1.0 - 0.01 * i for i in range(28)] + [0.9] * 22
    assert first_stop(es, losses) == 38 and es.best_epoch == 28


def test_early_stopping_never_stops_while_improving():
    assert first_stop(EarlyStopping(10, 30), [1.0 - 0.01 * i for i in range(50)]) is None


def test_get_device_env_override(monkeypatch):
    monkeypatch.setenv("MAMO_DEVICE", "cpu")
    assert get_device() == torch.device("cpu")


def test_train_one_run_smoke(tmp_path, tiny_loaders, cfg):
    train_one_run("densenet121_cbam", 42, cfg, tiny_loaders, torch.ones(4), tmp_path)
    assert {p.name for p in tmp_path.iterdir()} >= {"best.pt", "last.pt", "history.csv", "train_time.json", "config.json"}
    h = pd.read_csv(tmp_path / "history.csv")
    assert list(h.columns) == HISTORY_COLUMNS and len(h) == 2 and np.isfinite(h.train_loss).all()
    assert set(json.load(open(tmp_path / "train_time.json"))) == {
        "total_s", "sec_per_epoch", "epochs_run", "best_epoch", "device", "machine"}
    build_model("densenet121_cbam", pretrained=False).load_state_dict(torch.load(tmp_path / "best.pt"))
