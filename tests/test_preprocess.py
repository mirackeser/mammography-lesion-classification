from pathlib import Path

import cv2
import numpy as np
import pytest

from src.data.preprocess import build_cache, pad_to_square, preprocess_image, resize_square


def test_pad_to_square_centers_content():
    out = pad_to_square(np.full((10, 4), 200, np.uint8))
    assert out.shape == (10, 10)
    assert (out[:, 3:7] == 200).all() and (out[:, :3] == 0).all() and (out[:, 7:] == 0).all()


def test_pad_to_square_wide_image():
    out = pad_to_square(np.full((4, 10), 200, np.uint8))
    assert out.shape == (10, 10) and (out[3:7, :] == 200).all() and (out[:3, :] == 0).all()


def test_resize_square_output_size():
    assert resize_square(np.zeros((500, 500), np.uint8), 224).shape == (224, 224)
    assert resize_square(np.zeros((20, 20), np.uint8), 224).shape == (224, 224)


@pytest.mark.parametrize("h,w", [(60, 900), (30, 20), (1200, 1100)])
def test_preprocess_extreme_shapes(tmp_path, h, w):
    p = tmp_path / "x.png"
    cv2.imwrite(str(p), np.random.default_rng(0).integers(0, 255, (h, w), np.uint8))
    out = preprocess_image(p, 224)
    assert out.shape == (224, 224) and out.dtype == np.uint8


def test_preprocess_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        preprocess_image(tmp_path / "yok.png")


def test_build_cache_writes_then_skips(tmp_path, small_manifest):
    raw = tmp_path / "raw"
    assert build_cache(small_manifest, tmp_path / "c", raw) == 3
    assert build_cache(small_manifest, tmp_path / "c", raw) == 0
    assert cv2.imread(str(tmp_path / "c" / "case0.png"), cv2.IMREAD_GRAYSCALE).shape == (224, 224)


def test_build_cache_joins_raw_root(tmp_path, small_manifest):
    """crop_path göreli: yol raw_root ile birleştirilir; yanlış kök dosyayı bulamaz."""
    assert not Path(small_manifest["crop_path"][0]).is_absolute()
    with pytest.raises(FileNotFoundError):
        build_cache(small_manifest, tmp_path / "c1", tmp_path / "baska_kok")
    build_cache(small_manifest, tmp_path / "c2", tmp_path / "raw")
    expected = preprocess_image(tmp_path / "raw" / "jpeg" / "crop1.png", 224)
    got = cv2.imread(str(tmp_path / "c2" / "case1.png"), cv2.IMREAD_GRAYSCALE)
    assert np.array_equal(got, expected)
