"""Görüntü ön işleme (PDF §4.1–4.2): OpenCV ile okuma, kareye tamamlama, 224×224."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def pad_to_square(img: np.ndarray, fill: int = 0) -> np.ndarray:
    """Görüntüyü ortalayarak siyah kenar boşluğuyla kareye tamamlar (en-boy oranı korunur)."""
    h, w = img.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    return cv2.copyMakeBorder(img, top, s - h - top, left, s - w - left, cv2.BORDER_CONSTANT, value=fill)


def resize_square(img: np.ndarray, size: int = 224) -> np.ndarray:
    """Kare görüntüyü size×size yapar: küçültmede INTER_AREA, büyütmede INTER_LINEAR."""
    interp = cv2.INTER_AREA if img.shape[0] > size else cv2.INTER_LINEAR
    return cv2.resize(img, (size, size), interpolation=interp)


def preprocess_image(path: Path, size: int = 224) -> np.ndarray:
    """Kırpıntıyı gri seviye okur, kareye tamamlar ve size×size uint8 döndürür."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Görüntü okunamadı: {path}")
    return resize_square(pad_to_square(img), size)


def build_cache(manifest: pd.DataFrame, out_dir: Path, raw_root: Path, size: int = 224) -> int:
    """Her satır için <out_dir>/<case_id>.png yazar; var olanları atlar. Yazılan dosya sayısını döndürür.

    manifest["crop_path"] raw_root'a göredir; okunan dosya raw_root / crop_path olur.
    """
    out_dir, raw_root = Path(out_dir), Path(raw_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for case_id, crop_path in zip(manifest["case_id"], manifest["crop_path"]):
        target = out_dir / f"{case_id}.png"
        if target.exists():
            continue
        cv2.imwrite(str(target), preprocess_image(raw_root / crop_path, size))
        written += 1
    return written
