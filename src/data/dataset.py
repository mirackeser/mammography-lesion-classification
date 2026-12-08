"""PyTorch Dataset ve DataLoader'lar (PDF §4.3–4.4).

Normalizasyon ImageNet ön-eğitimli ağırlıkların beklediği değerlerle yapılır.
Veri artırma yalnızca eğitim kümesine uygulanır ve yalnızca PDF'teki dört dönüşümü içerir.
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _Transform:
    """uint8 gri görüntü (H×W) → normalize edilmiş 3×H×W float tensör."""

    def __init__(self, train: bool, aug: dict):
        self.augment = None
        if train:
            t = aug["translate"]
            self.augment = T.Compose([
                T.RandomHorizontalFlip(p=aug["hflip_p"]),                     # yatay çevirme
                T.RandomAffine(degrees=aug["rotation_deg"],                    # küçük açılı döndürme
                               translate=(t, t),                               # hafif öteleme
                               scale=tuple(aug["scale"]),                      # kontrollü zoom
                               interpolation=T.InterpolationMode.BILINEAR, fill=0),
            ])
        self.normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __call__(self, img: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(img)).float().div(255.0).unsqueeze(0)   # 1×H×W, [0,1]
        if self.augment is not None:
            x = self.augment(x)
        return self.normalize(x.repeat(3, 1, 1))                                          # gri → 3 kanal


def build_transforms(train: bool, aug: dict) -> _Transform:
    return _Transform(train, aug)


class CBISDataset(Dataset):
    """Önbellekteki 224×224 PNG'leri okur; (tensör, etiket) döndürür."""

    def __init__(self, df: pd.DataFrame, image_dir: Path, train: bool, aug: dict):
        self.image_dir = Path(image_dir)
        self.case_ids: list[str] = list(df["case_id"])
        self.labels: list[int] = [int(v) for v in df["label"]]
        self.transform = build_transforms(train, aug)

    def __len__(self) -> int:
        return len(self.case_ids)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        img = cv2.imread(str(self.image_dir / f"{self.case_ids[i]}.png"), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(self.image_dir / f"{self.case_ids[i]}.png")
        return self.transform(img), self.labels[i]


def _seed_worker(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def make_loaders(splits: pd.DataFrame, image_dir: Path, cfg: dict, seed: int) -> dict[str, DataLoader]:
    """train/val/test DataLoader'ları. Yalnızca train karıştırılır ve artırılır."""
    tr = cfg["train"]
    g = torch.Generator().manual_seed(seed)
    loaders = {}
    for name in ("train", "val", "test"):
        ds = CBISDataset(splits[splits["split"] == name], image_dir, train=(name == "train"), aug=cfg["augment"])
        loaders[name] = DataLoader(ds, batch_size=tr["batch_size"], shuffle=(name == "train"),
                                   num_workers=tr["num_workers"], persistent_workers=tr["num_workers"] > 0,
                                   worker_init_fn=_seed_worker, generator=g)
    return loaders
