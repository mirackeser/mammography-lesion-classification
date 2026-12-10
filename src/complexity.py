"""Model karmaşıklığı: parametre sayısı, dosya boyutu, çıkarım süresi."""
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.train import _sync


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def checkpoint_size_mb(path: Path) -> float:
    return Path(path).stat().st_size / 1024 ** 2


def inference_ms_per_image(model: nn.Module, device: torch.device, n_warmup: int = 10, n_runs: int = 50,
                           image_size: int = 224) -> float:
    """Batch 1, 3×image_size×image_size girdi ile görüntü başına medyan çıkarım gecikmesi (ms).

    Her ileri geçiş ayrı ölçülür (öncesinde ve sonrasında senkronizasyon); medyan, geçici
    takılmalara (başka iş, ısıl kısıtlama) karşı ortalamadan daha dayanıklıdır.
    """
    model = model.to(device).eval()
    x = torch.randn(1, 3, image_size, image_size, device=device)
    times = []
    with torch.no_grad():
        for _ in range(n_warmup):
            model(x)
        for _ in range(n_runs):
            _sync(device)
            t0 = time.perf_counter()
            model(x)
            _sync(device)
            times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1000.0)
