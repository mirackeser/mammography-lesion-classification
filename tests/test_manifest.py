from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.data.manifest import (MANIFEST_COLUMNS, build_manifest, class_count_table, dedupe_rows,
                               is_binary_mask, series_uid_from_path)
from tests.conftest import read_gray


def test_series_uid_from_path_strips_whitespace():
    assert series_uid_from_path("Mass-Training_P_00001_LCC_1/1.3.STUDY/1.3.SERIES/000000.dcm\n") == "1.3.SERIES"


def test_is_binary_mask_survives_jpeg():
    jpeg = lambda a: cv2.imdecode(cv2.imencode(".jpg", a)[1], cv2.IMREAD_GRAYSCALE)
    mask = np.zeros((64, 48), np.uint8)
    mask[20:40, 10:30] = 255
    crop = np.random.default_rng(0).integers(0, 255, (64, 48), np.uint8)
    assert is_binary_mask(jpeg(mask)) and not is_binary_mask(jpeg(crop))


def test_build_manifest_resolves_crops_and_logs_exclusions(fake_cbis):
    m, ex = build_manifest(fake_cbis)
    assert len(m) == 4 and len(ex) == 4
    assert sorted(ex["reason"]) == ["case_mismatch", "no_candidates", "only_masks", "type_mismatch"]
    assert all(not is_binary_mask(read_gray(fake_cbis / p)) for p in m["crop_path"])
    by_id = m.set_index("case_id")
    assert by_id.loc["mass_train_P_00002_RIGHT_MLO_1", "label"] == 0    # B: yer değişmiş yollar
    assert by_id.loc["calc_train_P_00001_LEFT_MLO_1", "label"] == 2     # C: BWC + yanlış etiketli seri


def test_manifest_crop_paths_are_relative_posix(fake_cbis):
    m, _ = build_manifest(fake_cbis)
    for p in m["crop_path"]:
        assert not Path(p).is_absolute() and "\\" not in p and p.startswith("jpeg/")
        assert (fake_cbis / p).is_file()
    assert str(fake_cbis) not in "".join(m["crop_path"])


def test_manifest_schema_and_identity(fake_cbis):
    m, _ = build_manifest(fake_cbis)
    assert list(m.columns) == MANIFEST_COLUMNS and m["case_id"].is_unique
    assert set(m.loc[m.patient_id == "P_00001", "lesion_type"]) == {"mass", "calc"}


def test_dedupe_rows_rules():
    df = pd.DataFrame({
        "case_id":   ["c1", "c2", "c3", "c4", "c5", "c5"],
        "crop_path": ["p1", "p1", "p2", "p2", "p3", "p4"],
        "label":     [0, 0, 0, 1, 2, 2],
    })
    kept, dropped = dedupe_rows(df)
    assert list(kept["case_id"]) == ["c1", "c5"] and list(kept["crop_path"]) == ["p1", "p3"]
    assert sorted(dropped["reason"]) == ["conflicting_labels", "conflicting_labels",
                                         "duplicate_case_id", "duplicate_crop"]


def test_class_count_table(fake_cbis):
    t = class_count_table(build_manifest(fake_cbis)[0])
    assert list(t.columns) == ["Sınıf No", "Sınıf Adı", "Görüntü Sayısı", "Resmi Train", "Resmi Test",
                               "BENIGN_WITHOUT_CALLBACK"]
    assert t.iloc[-1]["Görüntü Sayısı"] == 4 and t.iloc[2]["BENIGN_WITHOUT_CALLBACK"] == 1
