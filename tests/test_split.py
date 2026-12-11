import pandas as pd
import pytest

from src.data.split import assert_split_ok, limit_per_split, make_patient_split, split_report


@pytest.fixture(scope="module")
def split_df(fake_manifest):
    """Varsayılan ayarlarla (50 aday) bölme bir kez hesaplanır, testler paylaşır."""
    return make_patient_split(fake_manifest)


def test_split_columns_and_values(split_df):
    assert list(split_df.columns) == ["case_id", "patient_id", "label", "split"]
    assert set(split_df.split) == {"train", "val", "test"}


def test_no_patient_overlap(split_df):
    assert split_report(split_df)["patient_overlap"] == 0


def test_sizes_and_class_shares_within_tolerance(split_df):
    r = split_report(split_df)
    assert r["max_size_dev_pp"] <= 2.0 and r["max_class_dev_pp"] <= 2.0
    assert_split_ok(r, tol_pp=2.0)


def test_deterministic(fake_manifest):
    pd.testing.assert_frame_equal(make_patient_split(fake_manifest, n_candidates=3),
                                  make_patient_split(fake_manifest, n_candidates=3))


def test_multiclass_patient_kept_together(split_df):
    assert split_df.loc[split_df.patient_id == "P_MULTI", "split"].nunique() == 1


def test_split_report_detects_overlap():
    df = pd.DataFrame({"case_id": ["a", "b"], "patient_id": ["P1", "P1"], "label": [0, 0], "split": ["train", "test"]})
    assert split_report(df)["patient_overlap"] == 1


def test_limit_per_split_keeps_every_class():
    # gerçek splits.csv gibi sınıfa göre sıralı: ilk N satır yalnızca 0/1 sınıflarını içerirdi
    df = pd.DataFrame({"case_id": [f"c{i}" for i in range(400)], "label": [i % 4 for i in range(400)],
                       "split": ["train"] * 200 + ["val"] * 100 + ["test"] * 100})
    df = df.sort_values(["split", "label"], kind="stable").reset_index(drop=True)
    out = limit_per_split(df, 8)
    assert out.groupby("split").size().to_dict() == {"test": 8, "train": 8, "val": 8}
    assert (out.groupby(["split", "label"]).size() == 2).all() and out.groupby("split")["label"].nunique().eq(4).all()
    assert list(out.index) == sorted(out.index)                         # özgün sıra korunur, deterministik
    assert out.equals(limit_per_split(df, 8))
    with pytest.raises(ValueError):
        limit_per_split(df, 3)                                          # her sınıftan en az bir örnek gerekir
