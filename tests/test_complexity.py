import time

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


class _StallOnce(nn.Module):
    """Her çağrıda 1 ms uyur; yalnızca bir çağrıda 0,2 s uyur (geçici takılma benzetimi)."""

    def __init__(self, stall_call: int):
        super().__init__()
        self.calls, self.stall_call = 0, stall_call

    def forward(self, x):
        self.calls += 1
        time.sleep(0.2 if self.calls == self.stall_call else 0.001)
        return x


def test_inference_time_is_robust_to_one_stall():
    ms = inference_ms_per_image(_StallOnce(stall_call=4), torch.device("cpu"), 0, 11)
    assert ms < 5


class _ShapeRecorder(nn.Module):
    def __init__(self):
        super().__init__()
        self.shapes = set()

    def forward(self, x):
        self.shapes.add(tuple(x.shape))
        return x


def test_inference_time_uses_given_image_size():
    m = _ShapeRecorder()
    inference_ms_per_image(m, torch.device("cpu"), 0, 2, image_size=448)
    assert m.shapes == {(1, 3, 448, 448)}
