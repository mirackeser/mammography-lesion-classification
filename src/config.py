"""Proje ayarlarının (config.yaml) okunması."""
from __future__ import annotations

import os
from pathlib import Path

import yaml


def load_config(path: str | Path = "config.yaml") -> dict:
    """config.yaml dosyasını iç içe bir dict olarak okur.

    `paths.raw_root` yazıldığı gibi kalır (`~` açılmaz); böylece koşu kayıtlarına (config.json) ev klasörü
    yazılmaz. Ham veriyi okuyan kod yolu için `resolve_raw_root(cfg)` kullanılır.
    """
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def resolve_raw_root(cfg: dict) -> Path:
    """`paths.raw_root` içindeki `~` işaretini kullanıcının ev klasörüne açar (her bilgisayarda doğru yol)."""
    return Path(os.path.expanduser(cfg["paths"]["raw_root"]))
