import pytest
import torch
from torch import nn

from src.models.cbam import CBAM
from src.models.factory import (MODEL_NAMES, add_cbam, build_model, build_model_from_cfg, classifier_layer,
                                 predict_proba)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_models_output_four_logits(name):
    m = build_model(name, pretrained=False).eval()
    with torch.no_grad():
        assert m(torch.randn(2, 3, 224, 224)).shape == (2, 4)


def test_cbam_preserves_shape_and_bounds():
    cbam = CBAM(256)
    y = cbam(torch.randn(2, 256, 28, 28))
    s = cbam.last_spatial_map
    assert y.shape == (2, 256, 28, 28) and s.shape == (2, 1, 28, 28) and (s > 0).all() and (s < 1).all()


def test_cbam_placement_and_parameter_overhead():
    base, cb = build_model("densenet121", pretrained=False), build_model("densenet121_cbam", pretrained=False)
    assert [n for n, _ in cb.features.named_children()] == [
        "conv0", "norm0", "relu0", "pool0",
        "denseblock1", "cbam1", "transition1", "denseblock2", "cbam2", "transition2",
        "denseblock3", "cbam3", "transition3", "denseblock4", "cbam4", "norm5"]
    assert [getattr(cb.features, f"cbam{i}").channels for i in range(1, 5)] == [256, 512, 1024, 1024]
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(cb) - n(base) == 303_496


def test_add_cbam_keeps_pretrained_weights():
    torch.manual_seed(0)
    base = build_model("densenet121", pretrained=False)
    w = base.features.conv0.weight.clone()
    assert torch.equal(add_cbam(base).features.conv0.weight, w)


def test_heads_replaced():
    d, e = build_model("densenet121", pretrained=False), build_model("efficientnet_b0", pretrained=False)
    assert (d.classifier.in_features, d.classifier.out_features) == (1024, 4)
    assert isinstance(e.classifier[0], nn.Dropout) and e.classifier[0].p == 0.2 and e.classifier[1].out_features == 4
    assert classifier_layer(d) is d.classifier and classifier_layer(e) is e.classifier[1]


def test_predict_proba_sums_to_one():
    assert torch.allclose(predict_proba(torch.randn(5, 4)).sum(1), torch.ones(5))


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        build_model("resnet50")


def _cfg(head_dropout=None) -> dict:
    """En küçük model config'i; head_dropout None ise anahtar hiç yazılmaz (v1 config'i)."""
    train = {} if head_dropout is None else {"head_dropout": head_dropout}
    return {"data": {"num_classes": 4}, "cbam": {"reduction": 16, "kernel_size": 7}, "train": train}


def test_head_dropout_none_keeps_v1_layout():
    assert isinstance(build_model("densenet121", pretrained=False).classifier, nn.Linear)
    assert isinstance(build_model("densenet121_cbam", pretrained=False).classifier, nn.Linear)
    for name in MODEL_NAMES:
        torch.manual_seed(0)
        v1_state = build_model(name, pretrained=False).state_dict()          # v1 checkpoint düzeni
        build_model_from_cfg(name, _cfg(), pretrained=False).load_state_dict(v1_state, strict=True)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_head_dropout_uniform(name):
    m = build_model_from_cfg(name, _cfg(0.3), pretrained=False)
    head = list(m.classifier)
    linear = classifier_layer(m)
    assert isinstance(head[-1], nn.Linear) and head[-1] is linear and linear.out_features == 4
    assert isinstance(head[-2], nn.Dropout) and head[-2].p == 0.3          # sınıflandırıcıdan hemen önce
    assert sum(isinstance(x, nn.Dropout) for x in head) == 1
    m.eval()
    with torch.no_grad():
        assert m(torch.randn(1, 3, 64, 64)).shape == (1, 4)


def test_build_model_from_cfg_reads_cbam_settings():
    cfg = _cfg()
    cfg["cbam"] = {"reduction": 8, "kernel_size": 3}
    cbam = build_model_from_cfg("densenet121_cbam", cfg, pretrained=False).features.cbam1
    assert cbam.channel_attention.mlp[0].out_channels == 256 // 8
    assert cbam.spatial_attention.conv.kernel_size == (3, 3)
