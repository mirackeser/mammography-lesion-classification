import pandas as pd
import pytest

from src.data.split import assert_split_ok, make_patient_split, split_report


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
