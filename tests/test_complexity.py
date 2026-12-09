import torch
from torch import nn

from src.complexity import checkpoint_size_mb, count_parameters, inference_ms_per_image
from src.models.factory import build_model


def test_count_parameters():
    assert count_parameters(nn.Linear(10, 4)) == 44


def test_checkpoint_size_mb(tmp_path):
    p = tmp_path / "x.bin"; p.write_bytes(b"0" * 1024 ** 2)
    assert checkpoint_size_mb(p) == 1.0


def test_inference_time_positive():
    assert inference_ms_per_image(build_model("efficientnet_b0", pretrained=False).eval(), torch.device("cpu"), 1, 2) > 0
