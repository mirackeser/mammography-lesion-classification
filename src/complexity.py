"""Model karmaşıklığı: parametre sayısı, dosya boyutu, çıkarım süresi."""
import time
from pathlib import Path

import torch
from torch import nn

from src.train import _sync


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def checkpoint_size_mb(path: Path) -> float:
    return Path(path).stat().st_size / 1024 ** 2


def inference_ms_per_image(model: nn.Module, device: torch.device, n_warmup: int = 10, n_runs: int = 50) -> float:
    """Batch 1, 3x224x224 girdi ile görüntü başına ortalama çıkarım süresi (ms); zamanlayıcı senkronize."""
    model = model.to(device).eval()
    x = torch.randn(1, 3, 224, 224, device=device)
    with torch.no_grad():
        for _ in range(n_warmup):
            model(x)
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            model(x)
        _sync(device)
        elapsed = time.perf_counter() - t0
    return elapsed / n_runs * 1000.0
