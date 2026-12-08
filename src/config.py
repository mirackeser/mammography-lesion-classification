"""Proje ayarlarının (config.yaml) okunması."""
from __future__ import annotations

import os
from pathlib import Path

import yaml


def load_config(path: str | Path = "config.yaml") -> dict:
    """config.yaml dosyasını iç içe bir dict olarak okur.

    `paths.raw_root` içindeki `~` işareti kullanıcının ev klasörüne açılır,
    böylece veri seti yolu her bilgisayarda doğru çözülür.
    """
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"]["raw_root"] = os.path.expanduser(cfg["paths"]["raw_root"])
    return cfg
