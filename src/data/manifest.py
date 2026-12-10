"""CBIS-DDSM metadata'sının görüntülerle eşleştirilmesi (PDF §3).

Her case CSV satırı (bir görünümdeki bir anormallik) bir kırpılmış ROI görüntüsüne
eşlenir. Kaggle sürümünde kırpıntı ve maske yolları bazı kayıtlarda yer değiştirmiş
olduğu için seçim hem `dicom_info.csv` açıklamasına hem de görüntü içeriğine bakar.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from src.data.labels import CLASS_NAMES, label_from

MANIFEST_COLUMNS = ["case_id", "patient_id", "breast_side", "view", "abnormality_id", "lesion_type",
                    "pathology_raw", "label", "label_name", "source_csv", "official_split", "crop_path",
                    "image_h", "image_w", "assessment", "subtlety"]

# (dosya adı, lezyon tipi, resmi ayrım)
CASE_FILES = [
    ("mass_case_description_train_set.csv", "mass", "train"),
    ("mass_case_description_test_set.csv", "mass", "test"),
    ("calc_case_description_train_set.csv", "calc", "train"),
    ("calc_case_description_test_set.csv", "calc", "test"),
]
_ABN_TYPE = {"mass": "mass", "calcification": "calc"}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Sütun adlarını küçük harfe çevirir; boşlukları kırpar ve `_` yapar."""
    out = df.copy()
    out.columns = ["_".join(str(c).strip().lower().split()) for c in out.columns]
    return out


def series_uid_from_path(dcm_path: str) -> str:
    """'<vaka>/<study uid>/<series uid>/000000.dcm' yolundan seri UID'sini döndürür."""
    return dcm_path.strip().split("/")[2].strip()


def _ref_from_path(dcm_path: str) -> str:
    """Yolun ilk bileşeni: vaka referansı (ör. Mass-Training_P_00001_LCC_1)."""
    return dcm_path.strip().split("/")[0].strip()


def load_dicom_index(raw_root: Path) -> pd.DataFrame:
    """dicom_info.csv'yi seri UID → yerel JPEG yolu tablosuna çevirir."""
    raw_root = Path(raw_root)
    info = pd.read_csv(raw_root / "csv" / "dicom_info.csv")
    rel = info["image_path"].astype(str).str.strip().str.split("jpeg/", n=1).str[1]
    return pd.DataFrame({
        "series_uid": info["SeriesInstanceUID"].astype(str).str.strip(),
        "series_description": info["SeriesDescription"].fillna("").astype(str).str.strip().str.lower(),
        "dicom_patient_ref": info["PatientID"].astype(str).str.strip(),
        "jpeg_path": [str(raw_root / "jpeg" / r) for r in rel],
    })


def is_binary_mask(img: np.ndarray) -> bool:
    """Görüntü ikili bir ROI maskesi mi? (JPEG artefaktlarına toleranslı)

    Maskede piksellerin neredeyse tamamı siyah (≤10) ya da beyazdır (≥245) ve az da olsa
    beyaz bölge vardır. Gerçek mamografi kırpıntısında ara gri tonlar baskındır.
    """
    extreme = ((img <= 10) | (img >= 245)).mean()
    white = (img >= 245).mean()
    return bool(extreme >= 0.98 and white >= 0.001)


def resolve_crop_path(row: pd.Series, dicom_index: pd.DataFrame) -> tuple[str | None, str]:
    """Bir case satırının kırpılmış görüntüsünü bulur → (yol, "ok") ya da (None, neden)."""
    uids = {series_uid_from_path(row["cropped_image_file_path"]),
            series_uid_from_path(row["roi_mask_file_path"])}
    cands = dicom_index[dicom_index["series_uid"].isin(uids)]
    if cands.empty:
        return None, "no_candidates"
    ref = _ref_from_path(row["cropped_image_file_path"])
    cands = cands[cands["dicom_patient_ref"] == ref]          # R3.3: görüntü bu vakaya mı ait?
    if cands.empty:
        return None, "case_mismatch"
    cands = cands.assign(_pref=(cands["series_description"] != "cropped images").astype(int))
    cands = cands.sort_values("_pref", kind="stable")
    readable = False
    for p in cands["jpeg_path"]:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        readable = True
        if not is_binary_mask(img):
            return p, "ok"
    return None, ("only_masks" if readable else "file_missing")


def dedupe_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aynı kırpıntıya ya da aynı case_id'ye düşen satırları ayıklar → (tutulan, dışlanan)."""
    keep_mask = pd.Series(True, index=df.index)
    reasons = pd.Series("", index=df.index, dtype=object)
    for _, grp in df.groupby("crop_path", sort=False):
        if len(grp) == 1:
            continue
        if grp["label"].nunique() > 1:
            keep_mask[grp.index] = False
            reasons[grp.index] = "conflicting_labels"
        else:
            keep_mask[grp.index[1:]] = False
            reasons[grp.index[1:]] = "duplicate_crop"
    dup_id = df["case_id"].duplicated(keep="first") & keep_mask
    keep_mask[dup_id] = False
    reasons[dup_id] = "duplicate_case_id"
    dropped = df[~keep_mask].assign(reason=reasons[~keep_mask])
    return df[keep_mask].copy(), dropped


def build_manifest(raw_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dört case CSV'sini okuyup manifest ve dışlananlar tablolarını üretir."""
    raw_root = Path(raw_root)
    dicom_index = load_dicom_index(raw_root)
    rows, excluded = [], []
    for fname, lesion_type, official_split in CASE_FILES:
        df = normalize_columns(pd.read_csv(raw_root / "csv" / fname))
        for i, r in df.iterrows():
            pid = str(r["patient_id"]).strip()
            base = {"source_csv": fname, "row_index": i, "patient_id": pid}
            if _ABN_TYPE.get(str(r["abnormality_type"]).strip().lower()) != lesion_type:
                excluded.append({**base, "reason": "type_mismatch"})
                continue
            path, reason = resolve_crop_path(r, dicom_index)
            if path is None:
                excluded.append({**base, "reason": reason})
                continue
            w, h = Image.open(path).size
            side, view = str(r["left_or_right_breast"]).strip(), str(r["image_view"]).strip()
            abn = int(r["abnormality_id"])
            pathology = str(r["pathology"]).strip().upper()
            label = label_from(lesion_type, pathology)
            rows.append({
                **base,
                "case_id": f"{lesion_type}_{official_split}_{pid}_{side}_{view}_{abn}",
                "breast_side": side, "view": view, "abnormality_id": abn,
                "lesion_type": lesion_type, "pathology_raw": pathology,
                "label": label, "label_name": CLASS_NAMES[label],
                "official_split": official_split,
                "crop_path": Path(path).relative_to(raw_root).as_posix(),    # raw_root'a göre, POSIX
                "image_h": h, "image_w": w,
                "assessment": r.get("assessment"), "subtlety": r.get("subtlety"),
            })
    manifest = pd.DataFrame(rows)
    kept, dropped = dedupe_rows(manifest)
    excluded += dropped[["source_csv", "row_index", "patient_id", "reason"]].to_dict("records")
    exclusions = pd.DataFrame(excluded, columns=["source_csv", "row_index", "patient_id", "reason"])
    return kept[MANIFEST_COLUMNS].reset_index(drop=True), exclusions


def class_count_table(manifest: pd.DataFrame) -> pd.DataFrame:
    """PDF §3: dört sınıfın görüntü sayıları tablosu (resmi ayrım ve BWC kırılımıyla)."""
    out = []
    for k, name in enumerate(CLASS_NAMES):
        sub = manifest[manifest["label"] == k]
        out.append({"Sınıf No": k, "Sınıf Adı": name, "Görüntü Sayısı": len(sub),
                    "Resmi Train": int((sub["official_split"] == "train").sum()),
                    "Resmi Test": int((sub["official_split"] == "test").sum()),
                    "BENIGN_WITHOUT_CALLBACK": int((sub["pathology_raw"] == "BENIGN_WITHOUT_CALLBACK").sum())})
    t = pd.DataFrame(out)
    total = {"Sınıf No": "", "Sınıf Adı": "Toplam", **t.drop(columns=["Sınıf No", "Sınıf Adı"]).sum().to_dict()}
    return pd.concat([t, pd.DataFrame([total])], ignore_index=True)
