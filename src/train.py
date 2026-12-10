"""Ortak eğitim döngüsü (PDF §6). Üç model de birebir aynı kodla eğitilir.

- Optimizer: Adam (lr = 1e-4; isteğe bağlı train.weight_decay)
- Kayıp: sınıf ağırlıklı Cross Entropy  (softmax + categorical cross-entropy ile eşdeğer; isteğe bağlı
  train.label_smoothing)
- Early Stopping: train.monitor izlenir (val_loss → en düşük, val_macro_f1 → en yüksek);
  en az min_epochs (30), en fazla max_epochs (50)
- Zamanlayıcı (isteğe bağlı train.scheduler): ReduceLROnPlateau, izlenen ölçütle aynı yönde
- Model Checkpoint: izlenen ölçütün en iyi değerindeki ağırlıklar best.pt olarak saklanır

Yeni anahtarlar yoksa v1 davranışı geçerlidir: val_loss/min, zamanlayıcı yok, label smoothing 0, weight decay 0.
"""
from __future__ import annotations

import json
import os
import platform
import random
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torchvision
from sklearn.metrics import f1_score
from torch import nn

from src.models.factory import build_model_from_cfg

HISTORY_COLUMNS = ["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "val_macro_f1", "lr", "epoch_time_s"]
MONITOR_MODES = {"val_loss": "min", "val_macro_f1": "max"}      # izlenebilir ölçüt → iyi yön


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    """MAMO_DEVICE ortam değişkeni varsa onu, yoksa sırasıyla CUDA → MPS → CPU kullanır."""
    if os.environ.get("MAMO_DEVICE"):
        return torch.device(os.environ["MAMO_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_class_weights(labels: Sequence[int], num_classes: int = 4) -> torch.Tensor:
    """w_c = N / (K · n_c) — az örnekli sınıfın hatası kayıpta daha ağır sayılır (PDF §7)."""
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=num_classes)
    if (counts == 0).any():
        raise ValueError(f"Eğitim kümesinde örneği olmayan sınıf var: {counts.tolist()}")
    return torch.tensor(len(labels) / (num_classes * counts), dtype=torch.float32)


class EarlyStopping:
    """İzlenen ölçüt `patience` epoch iyileşmezse durdurur; ancak `min_epochs`'tan önce asla.

    mode="min": küçük değer iyidir (val_loss); mode="max": büyük değer iyidir (val_macro_f1).
    İyileşme kesin olmalıdır; eşit değer iyileşme sayılmaz (en iyi epoch ilk ulaşılan olur).
    """

    def __init__(self, patience: int = 10, min_epochs: int = 30, mode: str = "min"):
        if mode not in ("min", "max"):
            raise ValueError(f"mode 'min' ya da 'max' olmalı: {mode!r}")
        self.patience, self.min_epochs, self.mode = patience, min_epochs, mode
        self.best_value = float("inf") if mode == "min" else float("-inf")
        self.best_epoch, self.counter, self.improved = 0, 0, False

    def step(self, epoch: int, value: float) -> bool:
        self.improved = value < self.best_value if self.mode == "min" else value > self.best_value
        if self.improved:
            self.best_value, self.best_epoch, self.counter = value, epoch, 0
        else:
            self.counter += 1
        return epoch >= self.min_epochs and self.counter >= self.patience


def monitor_spec(tr: dict) -> tuple[str, str]:
    """(izlenen ölçüt, yön). train.monitor yoksa v1: ("val_loss", "min")."""
    monitor = tr.get("monitor", "val_loss")
    if monitor not in MONITOR_MODES:
        raise ValueError(f"train.monitor {sorted(MONITOR_MODES)} içinden olmalı: {monitor!r}")
    return monitor, MONITOR_MODES[monitor]


def build_optimizer(model: nn.Module, tr: dict) -> torch.optim.Adam:
    """Adam(lr); train.weight_decay yoksa 0 (v1)."""
    return torch.optim.Adam(model.parameters(), lr=tr["lr"], weight_decay=tr.get("weight_decay", 0.0))


def build_criterion(class_weights: torch.Tensor, tr: dict) -> nn.CrossEntropyLoss:
    """Sınıf ağırlıklı cross-entropy; train.label_smoothing yoksa 0 (v1)."""
    return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=tr.get("label_smoothing", 0.0))


def build_scheduler(optimizer, tr: dict, mode: str):
    """train.scheduler yoksa None (v1). {type: plateau, ...} → izlenen ölçütle aynı yönde ReduceLROnPlateau.

    threshold=0: "iyileşme" EarlyStopping'deki gibi kesin iyileşmedir; iki mekanizma aynı tanımı kullanır.
    """
    spec = tr.get("scheduler")
    if spec is None:
        return None
    if spec.get("type") != "plateau":
        raise ValueError(f"Desteklenen zamanlayıcı yalnızca 'plateau': {spec!r}")
    return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode=mode, factor=spec["factor"],
                                                      patience=spec["patience"], min_lr=spec["min_lr"],
                                                      threshold=0.0)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def run_epoch(model: nn.Module, loader, criterion, device: torch.device, optimizer=None) -> dict:
    """Bir epoch: optimizer verilirse eğitim, verilmezse değerlendirme modu."""
    train = optimizer is not None
    model.train(train)
    total_loss, y_true, y_pred = 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), torch.as_tensor(y).to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            y_true += y.tolist()
            y_pred += logits.argmax(1).tolist()
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return {"loss": total_loss / len(y_true), "acc": float((y_true == y_pred).mean()),
            "macro_f1": float(f1_score(y_true, y_pred, labels=range(4), average="macro", zero_division=0))}


def train_one_run(model_name: str, seed: int, cfg: dict, loaders: dict, class_weights: torch.Tensor,
                  out_dir: Path) -> dict:
    """Bir modeli bir tohumla eğitir; best.pt, last.pt, history.csv, train_time.json, config.json yazar."""
    out_dir = Path(out_dir)
    tr = cfg["train"]
    monitor, mode = monitor_spec(tr)                 # geçersiz ayar, hiçbir şey yazılmadan hata verir
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    device = get_device()
    model = build_model_from_cfg(model_name, cfg, pretrained=tr["pretrained"]).to(device)
    criterion = build_criterion(class_weights.to(device), tr)
    optimizer = build_optimizer(model, tr)
    scheduler = build_scheduler(optimizer, tr, mode)
    stopper = EarlyStopping(tr["patience"], tr["min_epochs"], mode)

    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump({**cfg, "model": model_name, "seed": seed, "torch": torch.__version__,
                   "torchvision": torchvision.__version__}, f, ensure_ascii=False, indent=2)

    history = []
    _sync(device)
    t0 = time.perf_counter()
    for epoch in range(1, tr["max_epochs"] + 1):
        e0 = time.perf_counter()
        trn = run_epoch(model, loaders["train"], criterion, device, optimizer)
        val = run_epoch(model, loaders["val"], criterion, device)
        _sync(device)
        history.append([epoch, trn["loss"], val["loss"], trn["acc"], val["acc"], val["macro_f1"],
                        optimizer.param_groups[0]["lr"], time.perf_counter() - e0])   # bu epoch'un lr'si
        value = val["loss"] if monitor == "val_loss" else val["macro_f1"]
        stop = stopper.step(epoch, value)
        if scheduler is not None:
            scheduler.step(value)                    # yeni lr bir sonraki epoch'tan itibaren geçerli
        if stopper.improved:
            torch.save(model.state_dict(), out_dir / "best.pt")
        pd.DataFrame(history, columns=HISTORY_COLUMNS).to_csv(out_dir / "history.csv", index=False)
        print(f"[{model_name} s{seed}] epoch {epoch:02d} | train_loss {trn['loss']:.4f} acc {trn['acc']:.3f} | "
              f"val_loss {val['loss']:.4f} acc {val['acc']:.3f} f1 {val['macro_f1']:.3f}"
              f"{' *' if stopper.improved else ''}", flush=True)
        if stop:
            break
    total = time.perf_counter() - t0
    torch.save(model.state_dict(), out_dir / "last.pt")

    summary = {"total_s": total, "sec_per_epoch": total / len(history), "epochs_run": len(history),
               "best_epoch": stopper.best_epoch, "monitor": monitor, "best_value": stopper.best_value,
               "device": device.type,
               "machine": f"{platform.machine()} | {platform.platform()}"}
    with open(out_dir / "train_time.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
