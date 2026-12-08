import pytest
import torch
from torch import nn

from src.models.cbam import CBAM
from src.models.factory import MODEL_NAMES, add_cbam, build_model, classifier_layer, predict_proba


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
