import numpy as np
import torch

from src.data.dataset import IMAGENET_MEAN, IMAGENET_STD, CBISDataset, build_transforms


def test_eval_transform_deterministic_and_normalized(aug):
    t = build_transforms(train=False, aug=aug)
    x = t(np.zeros((224, 224), np.uint8))
    assert x.shape == (3, 224, 224) and x.dtype == torch.float32
    for c in range(3):
        assert torch.allclose(x[c], torch.full((224, 224), -IMAGENET_MEAN[c] / IMAGENET_STD[c]))
    img = np.random.default_rng(0).integers(0, 255, (224, 224), np.uint8)
    assert torch.equal(t(img), t(img))


def test_train_transform_augments_with_equal_channels(aug):
    t = build_transforms(train=True, aug=aug)
    img = np.tile(np.arange(224, dtype=np.uint8), (224, 1))
    outs = [t(img) for _ in range(10)]
    assert any(not torch.equal(outs[0], o) for o in outs[1:])
    den = [outs[0][c] * IMAGENET_STD[c] + IMAGENET_MEAN[c] for c in range(3)]
    assert torch.allclose(den[0], den[1], atol=1e-6) and torch.allclose(den[1], den[2], atol=1e-6)


def test_dataset_items_and_case_ids(tmp_path, cached_split_df, aug):
    ds = CBISDataset(cached_split_df, tmp_path, train=False, aug=aug)
    x, y = ds[0]
    assert len(ds) == 3 and x.shape == (3, 224, 224) and isinstance(y, int) and y == 0
    assert ds.case_ids == list(cached_split_df.case_id)


def test_make_loaders_splits_and_shuffle(tmp_path, cached_split_df, aug):
    from src.data.dataset import make_loaders
    df = cached_split_df.assign(split=["train", "val", "test"])
    cfg = {"train": {"batch_size": 2, "num_workers": 0}, "augment": aug}
    loaders = make_loaders(df, tmp_path, cfg, seed=42)
    assert set(loaders) == {"train", "val", "test"}
    assert [loaders[s].dataset.case_ids for s in ("train", "val", "test")] == [["a"], ["b"], ["c"]]
    x, y = next(iter(loaders["val"]))
    assert x.shape == (1, 3, 224, 224) and y.tolist() == [2]
    assert loaders["val"].dataset.transform.augment is None and loaders["train"].dataset.transform.augment is not None
