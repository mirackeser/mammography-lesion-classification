"""Testlerde kullanılan ortak, sentetik veri fixture'ları."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

CASE_COLUMNS = ["patient_id", "left or right breast", "image view", "abnormality id",
                "abnormality type", "pathology", "assessment", "subtlety",
                "image file path", "cropped image file path", "ROI mask file path"]


def _crop(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 255, (64, 48), dtype=np.uint8)


def _mask() -> np.ndarray:
    m = np.zeros((64, 48), np.uint8)
    m[20:40, 10:30] = 255
    return m


@pytest.fixture
def fake_cbis(tmp_path: Path) -> Path:
    """Kaggle CBIS-DDSM yapısını taklit eden küçük bir veri klasörü (A–H satırları, plan Task 2)."""
    root = tmp_path / "cbis"
    (root / "csv").mkdir(parents=True)
    dicom_rows = []

    def add(uid, fname, img, desc, ref):
        p = root / "jpeg" / uid / fname
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), img)
        dicom_rows.append({"image_path": f"CBIS-DDSM/jpeg/{uid}/{fname}", "SeriesDescription": desc,
                           "SeriesInstanceUID": uid, "PatientID": ref})

    def path(ref, uid, suffix=""):
        return f"{ref}/1.3.STUDY/{uid}/000000.dcm{suffix}"

    # A: normal
    ra = "Mass-Training_P_00001_LCC_1"
    add("S_A_CROP", "1-1.jpg", _crop(1), "cropped images", ra)
    add("S_A_MASK", "1-1.jpg", _mask(), "ROI mask images", ra)
    # B: kırpıntı ve maske yolları yer değiştirmiş
    rb = "Mass-Training_P_00002_RMLO_1"
    add("S_B_CROP", "1-1.jpg", _crop(2), "cropped images", rb)
    add("S_B_MASK", "1-1.jpg", _mask(), "ROI mask images", rb)
    # C: aynı seride iki dosya, maske "cropped images" diye yanlış etiketli; yollar "\n" ile bitiyor
    rc = "Calc-Training_P_00001_LMLO_1"
    add("S_C", "1-1.jpg", _mask(), "cropped images", rc)
    add("S_C", "1-2.jpg", _crop(3), "ROI mask images", rc)
    # D: normal
    rd = "Calc-Test_P_00003_RCC_2"
    add("S_D_CROP", "1-1.jpg", _crop(4), "cropped images", rd)
    add("S_D_MASK", "1-1.jpg", _mask(), "ROI mask images", rd)
    # E: iki seri de yalnızca maske
    re_ = "Mass-Test_P_00004_LCC_1"
    add("S_E1", "1-1.jpg", _mask(), "cropped images", re_)
    add("S_E2", "1-1.jpg", _mask(), "ROI mask images", re_)
    # F: seri UID'leri dicom_info'da yok
    rf = "Calc-Test_P_00005_LCC_1"
    # G: dicom_info PatientID başka vakayı gösteriyor
    rg = "Mass-Training_P_00006_LCC_1"
    add("S_G_CROP", "1-1.jpg", _crop(5), "cropped images", "Mass-Training_P_09999_LCC_1")
    add("S_G_MASK", "1-1.jpg", _mask(), "ROI mask images", "Mass-Training_P_09999_LCC_1")
    # H: dosya mass ama abnormality type 'calcification'
    rh = "Mass-Training_P_00007_RCC_1"
    add("S_H_CROP", "1-1.jpg", _crop(6), "cropped images", rh)
    add("S_H_MASK", "1-1.jpg", _mask(), "ROI mask images", rh)

    def case(pid, side, view, abn, atype, pathology, crop_uid, mask_uid, ref, suffix=""):
        return [pid, side, view, abn, atype, pathology, 4, 3, f"{ref}/full.dcm",
                path(ref, crop_uid, suffix), path(ref, mask_uid, suffix)]

    mass_train = [
        case("P_00001", "LEFT", "CC", 1, "mass", "MALIGNANT", "S_A_CROP", "S_A_MASK", ra),
        case("P_00002", "RIGHT", "MLO", 1, "mass", "BENIGN", "S_B_MASK", "S_B_CROP", rb),
        case("P_00006", "LEFT", "CC", 1, "mass", "BENIGN", "S_G_CROP", "S_G_MASK", rg),
        case("P_00007", "RIGHT", "CC", 1, "calcification", "BENIGN", "S_H_CROP", "S_H_MASK", rh),
    ]
    mass_test = [case("P_00004", "LEFT", "CC", 1, "mass", "BENIGN", "S_E1", "S_E2", re_)]
    calc_train = [case("P_00001", "LEFT", "MLO", 1, "calcification", "BENIGN_WITHOUT_CALLBACK",
                       "S_C", "S_C", rc, suffix="\n")]
    calc_test = [
        case("P_00003", "RIGHT", "CC", 2, "calcification", "MALIGNANT", "S_D_CROP", "S_D_MASK", rd),
        case("P_00005", "LEFT", "CC", 1, "calcification", "BENIGN", "S_F_X", "S_F_Y", rf),
    ]
    for name, rows in [("mass_case_description_train_set.csv", mass_train),
                       ("mass_case_description_test_set.csv", mass_test),
                       ("calc_case_description_train_set.csv", calc_train),
                       ("calc_case_description_test_set.csv", calc_test)]:
        pd.DataFrame(rows, columns=CASE_COLUMNS).to_csv(root / "csv" / name, index=False)
    pd.DataFrame(dicom_rows).to_csv(root / "csv" / "dicom_info.csv", index=False)
    return root


def read_gray(path) -> np.ndarray:
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


@pytest.fixture(scope="session")
def fake_manifest() -> pd.DataFrame:
    """1.500 hastalı sentetik manifest; P_MULTI hastası iki farklı sınıfa sahip (plan Task 3)."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(1500):
        pid = f"P_{i:05d}"
        for j in range(int(rng.integers(1, 5))):
            rows.append({"case_id": f"{pid}_{j}", "patient_id": pid,
                         "label": int(rng.choice(4, p=[0.26, 0.22, 0.33, 0.19]))})
    rows += [{"case_id": "P_MULTI_0", "patient_id": "P_MULTI", "label": 0},
             {"case_id": "P_MULTI_1", "patient_id": "P_MULTI", "label": 3}]
    return pd.DataFrame(rows)


@pytest.fixture
def aug() -> dict:
    from src.config import load_config
    return load_config("config.yaml")["augment"]


@pytest.fixture
def small_manifest(tmp_path: Path) -> pd.DataFrame:
    """3 satır: case_id + raw_root (tmp_path/"raw") altındaki PNG dosyalarına göreli crop_path (80×50)."""
    rows = []
    for i in range(3):
        p = tmp_path / "raw" / "jpeg" / f"crop{i}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), np.random.default_rng(i).integers(0, 255, (80, 50), dtype=np.uint8))
        rows.append({"case_id": f"case{i}", "crop_path": f"jpeg/crop{i}.png"})
    return pd.DataFrame(rows)


@pytest.fixture
def cached_split_df(tmp_path: Path) -> pd.DataFrame:
    """3 satırlık bölme tablosu; her case_id için tmp_path/<case_id>.png (224×224) yazılır."""
    df = pd.DataFrame({"case_id": ["a", "b", "c"], "label": [0, 2, 3], "split": ["train"] * 3})
    for i, cid in enumerate(df.case_id):
        cv2.imwrite(str(tmp_path / f"{cid}.png"),
                    np.random.default_rng(10 + i).integers(0, 255, (224, 224), dtype=np.uint8))
    return df


class _TinyDS(torch.utils.data.Dataset):
    """Rastgele 3×64×64 tensörlerden oluşan küçük dataset; case_ids özelliği taşır."""

    def __init__(self, labels, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(len(labels), 3, 64, 64, generator=g)
        self.labels = list(labels)
        self.case_ids = [f"c{i}" for i in range(len(labels))]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.x[i], self.labels[i]


@pytest.fixture
def tiny_loaders():
    """train/val/test: her biri 8 örnek, etiketler [0,1,2,3]*2, batch 4 (plan Task 6)."""
    from torch.utils.data import DataLoader
    return {s: DataLoader(_TinyDS([0, 1, 2, 3] * 2, seed=k), batch_size=4, shuffle=(s == "train"), num_workers=0)
            for k, s in enumerate(("train", "val", "test"))}


@pytest.fixture
def tiny_eval_loader():
    """4 örnek, etiketler 0..3, case_ids c0..c3, batch 2, karıştırma yok (plan Task 7 ve 9)."""
    from torch.utils.data import DataLoader
    return DataLoader(_TinyDS([0, 1, 2, 3], seed=7), batch_size=2, shuffle=False, num_workers=0)


@pytest.fixture
def cfg() -> dict:
    import copy
    from src.config import load_config
    c = copy.deepcopy(load_config("config.yaml"))
    c["train"].update(max_epochs=2, min_epochs=1, pretrained=False, num_workers=0)
    return c
