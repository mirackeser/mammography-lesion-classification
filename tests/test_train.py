import copy
import json

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from src.models.factory import build_model
from src.train import (HISTORY_COLUMNS, EarlyStopping, build_criterion, build_optimizer, build_scheduler,
                       compute_class_weights, get_device, monitor_spec, train_one_run)

V2_TRAIN_KEYS = ("monitor", "scheduler", "label_smoothing", "weight_decay", "head_dropout")


def v1_cfg(cfg: dict) -> dict:
    """config.yaml v2 olsa bile v1 davranışını sınamak için v2 anahtarlarını siler."""
    c = copy.deepcopy(cfg)
    for k in V2_TRAIN_KEYS:
        c["train"].pop(k, None)
    c.pop("eval", None)
    return c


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
    train_one_run("densenet121_cbam", 42, v1_cfg(cfg), tiny_loaders, torch.ones(4), tmp_path)
    assert {p.name for p in tmp_path.iterdir()} >= {"best.pt", "last.pt", "history.csv", "train_time.json", "config.json"}
    h = pd.read_csv(tmp_path / "history.csv")
    assert list(h.columns) == HISTORY_COLUMNS and len(h) == 2 and np.isfinite(h.train_loss).all()
    tt = json.load(open(tmp_path / "train_time.json"))
    assert set(tt) == {"total_s", "sec_per_epoch", "epochs_run", "best_epoch", "device", "machine",
                       "monitor", "best_value"}
    assert tt["monitor"] == "val_loss" and tt["best_value"] == pytest.approx(h.val_loss.min())   # v1 davranışı
    assert tt["best_epoch"] == int(h.val_loss.idxmin()) + 1
    build_model("densenet121_cbam", pretrained=False).load_state_dict(torch.load(tmp_path / "best.pt"))


def test_early_stopping_max_mode():
    es = EarlyStopping(patience=1, min_epochs=30, mode="max")
    assert [es.step(e, v) for e, v in enumerate([0.5, 0.6, 0.55], 1)] == [False, False, False]   # min_epochs öncesi
    assert es.best_epoch == 2 and es.best_value == 0.6 and not es.improved


def test_early_stopping_min_mode_unchanged():
    losses = [1.0 - 0.01 * i for i in range(28)] + [0.9] * 22
    default, explicit = EarlyStopping(10, 30), EarlyStopping(10, 30, mode="min")
    assert first_stop(default, losses) == first_stop(explicit, losses) == 38
    assert default.best_epoch == explicit.best_epoch == 28 and default.best_value == pytest.approx(0.73)


def test_early_stopping_rejects_unknown_mode():
    with pytest.raises(ValueError):
        EarlyStopping(mode="maximum")


def test_v1_config_keeps_v1_protocol(cfg):
    tr = v1_cfg(cfg)["train"]
    model = torch.nn.Linear(2, 4)
    opt = build_optimizer(model, tr)
    assert monitor_spec(tr) == ("val_loss", "min")
    assert build_scheduler(opt, tr, "min") is None
    assert opt.param_groups[0]["weight_decay"] == 0 and opt.param_groups[0]["lr"] == 1e-4
    assert isinstance(opt, torch.optim.Adam) and build_criterion(torch.ones(4), tr).label_smoothing == 0.0


def test_v2_options_reach_optimizer_loss_and_scheduler(cfg):
    tr = {**cfg["train"], "monitor": "val_macro_f1", "label_smoothing": 0.1, "weight_decay": 1e-4,
          "scheduler": {"type": "plateau", "factor": 0.5, "patience": 3, "min_lr": 1e-6}}
    opt = build_optimizer(torch.nn.Linear(2, 4), tr)
    assert monitor_spec(tr) == ("val_macro_f1", "max")
    assert opt.param_groups[0]["weight_decay"] == 1e-4 and opt.param_groups[0]["lr"] == 1e-4
    assert build_criterion(torch.ones(4), tr).label_smoothing == 0.1
    sched = build_scheduler(opt, tr, "max")
    assert isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau)
    assert (sched.mode, sched.factor, sched.patience, sched.min_lrs) == ("max", 0.5, 3, [1e-6])
    with pytest.raises(ValueError):
        monitor_spec({**tr, "monitor": "val_acc"})
    with pytest.raises(ValueError):
        build_scheduler(opt, {**tr, "scheduler": {"type": "cosine"}}, "max")


def test_train_one_run_monitors_f1(tmp_path, tiny_loaders, cfg):
    c = v1_cfg(cfg)
    c["train"]["monitor"] = "val_macro_f1"
    train_one_run("densenet121", 42, c, tiny_loaders, torch.ones(4), tmp_path)
    tt = json.load(open(tmp_path / "train_time.json"))
    h = pd.read_csv(tmp_path / "history.csv")
    assert tt["monitor"] == "val_macro_f1" and tt["best_value"] == pytest.approx(h.val_macro_f1.max())
    assert tt["best_epoch"] == int(h.val_macro_f1.idxmax()) + 1       # eşitlikte ilk en yüksek
    assert list(h["lr"]) == pytest.approx([1e-4, 1e-4])                # zamanlayıcı yok


class _ConstDS(torch.utils.data.Dataset):
    """Bütün girdiler sıfır: model örnekleri ayırt edemez, macro F1 her epoch aynı kalır (öğrenmeyen veri)."""

    def __init__(self, n=8):
        self.labels, self.case_ids = [i % 4 for i in range(n)], [f"z{i}" for i in range(n)]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return torch.zeros(3, 64, 64), self.labels[i]


def test_train_one_run_plateau_reduces_lr(tmp_path, cfg):
    c = v1_cfg(cfg)
    c["train"].update(monitor="val_macro_f1", max_epochs=3, min_epochs=1,
                      scheduler={"type": "plateau", "factor": 0.5, "patience": 0, "min_lr": 1e-6})
    loaders = {s: DataLoader(_ConstDS(), batch_size=4, shuffle=False, num_workers=0) for s in ("train", "val", "test")}
    train_one_run("densenet121", 42, c, loaders, torch.ones(4), tmp_path)
    h = pd.read_csv(tmp_path / "history.csv")
    assert h.val_macro_f1.nunique() == 1                               # ölçüt hiç iyileşmiyor
    # Epoch 2 iyileşmeyen ilk epoch: patience 0 ile lr epoch 2 sonunda yarıya iner.
    # history.lr her epoch'un eğitildiği lr'dir; yeni lr ile eğitilen ilk epoch 3'tür.
    assert list(h["lr"]) == pytest.approx([1e-4, 1e-4, 5e-5])
    assert json.load(open(tmp_path / "train_time.json"))["best_epoch"] == 1
