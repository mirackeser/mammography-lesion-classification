import os
from pathlib import Path

from src.config import load_config, resolve_raw_root


def test_config_values_match_spec():
    cfg = load_config("config.yaml")
    assert cfg["data"]["image_size"] == 224 and cfg["data"]["num_classes"] == 4
    assert cfg["data"]["split_ratios"] == [0.70, 0.15, 0.15]
    assert cfg["train"]["batch_size"] == 32 and cfg["train"]["lr"] == 1e-4
    assert (cfg["train"]["min_epochs"], cfg["train"]["max_epochs"], cfg["train"]["patience"]) == (30, 50, 10)
    assert cfg["train"]["seeds"] == [42, 43, 44] and cfg["train"]["main_seed"] == 42
    assert cfg["models"] == ["densenet121", "efficientnet_b0", "densenet121_cbam"]


def test_load_config_keeps_tilde_and_resolve_raw_root_expands():
    cfg = load_config("config.yaml")
    assert cfg["paths"]["raw_root"].startswith("~")            # run snapshot'ına ev klasörü sızmaz
    resolved = resolve_raw_root(cfg)
    assert isinstance(resolved, Path) and resolved.is_absolute()
    assert resolved == Path(os.path.expanduser(cfg["paths"]["raw_root"]))
    assert "~" not in str(resolved)
