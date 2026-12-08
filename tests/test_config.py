from src.config import load_config


def test_config_values_match_spec():
    cfg = load_config("config.yaml")
    assert cfg["data"]["image_size"] == 224 and cfg["data"]["num_classes"] == 4
    assert cfg["data"]["split_ratios"] == [0.70, 0.15, 0.15]
    assert cfg["train"]["batch_size"] == 32 and cfg["train"]["lr"] == 1e-4
    assert (cfg["train"]["min_epochs"], cfg["train"]["max_epochs"], cfg["train"]["patience"]) == (30, 50, 10)
    assert cfg["train"]["seeds"] == [42, 43, 44] and cfg["train"]["main_seed"] == 42
    assert cfg["models"] == ["densenet121", "efficientnet_b0", "densenet121_cbam"]
    assert not cfg["paths"]["raw_root"].startswith("~")
