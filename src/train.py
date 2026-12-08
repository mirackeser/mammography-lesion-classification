"""Ortak eğitim döngüsü (PDF §6). Üç model de birebir aynı kodla eğitilir.

- Optimizer: Adam (lr = 1e-4)
- Kayıp: sınıf ağırlıklı Cross Entropy  (softmax + categorical cross-entropy ile eşdeğer)
- Early Stopping: val_loss izlenir; en az min_epochs (30), en fazla max_epochs (50)
- Model Checkpoint: en düşük val_loss'taki ağırlıklar best.pt olarak saklanır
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

from src.models.factory import build_model

HISTORY_COLUMNS = ["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "val_macro_f1", "lr", "epoch_time_s"]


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
    """val_loss `patience` epoch iyileşmezse durdurur; ancak `min_epochs`'tan önce asla."""

    def __init__(self, patience: int = 10, min_epochs: int = 30):
        self.patience, self.min_epochs = patience, min_epochs
        self.best_loss, self.best_epoch, self.counter, self.improved = float("inf"), 0, 0, False

    def step(self, epoch: int, val_loss: float) -> bool:
        self.improved = val_loss < self.best_loss
        if self.improved:
            self.best_loss, self.best_epoch, self.counter = val_loss, epoch, 0
        else:
            self.counter += 1
        return epoch >= self.min_epochs and self.counter >= self.patience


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
    out_dir.mkdir(parents=True, exist_ok=True)
    tr = cfg["train"]
    set_seed(seed)
    device = get_device()
    model = build_model(model_name, cfg["data"]["num_classes"], pretrained=tr["pretrained"],
                        cbam_reduction=cfg["cbam"]["reduction"], cbam_kernel=cfg["cbam"]["kernel_size"]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=tr["lr"])
    stopper = EarlyStopping(tr["patience"], tr["min_epochs"])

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
                        optimizer.param_groups[0]["lr"], time.perf_counter() - e0])
        stop = stopper.step(epoch, val["loss"])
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
               "best_epoch": stopper.best_epoch, "device": device.type,
               "machine": f"{platform.machine()} | {platform.platform()}"}
    with open(out_dir / "train_time.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
