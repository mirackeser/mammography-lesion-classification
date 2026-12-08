"""Dört sınıflı etiket tanımı (PDF §2). Sınıf numaraları sabittir."""
from __future__ import annotations

CLASS_NAMES: list[str] = ["Benign Mass", "Malignant Mass", "Benign Calcification", "Malignant Calcification"]

# CBIS-DDSM patoloji değerleri → iyi/kötü huylu.
# BENIGN_WITHOUT_CALLBACK: takip gerektirmeyen iyi huylu lezyon, bu yüzden benign sayılır.
_PATHOLOGY = {"BENIGN": 0, "BENIGN_WITHOUT_CALLBACK": 0, "MALIGNANT": 1}
_LESION = {"mass": 0, "calc": 1}


def label_from(lesion_type: str, pathology: str) -> int:
    """Lezyon tipi (mass/calc) ve patolojiden 0–3 arası sınıf numarasını üretir.

    Sınıf = 2 * lezyon_tipi + patoloji  →  0 Benign Mass, 1 Malignant Mass,
    2 Benign Calcification, 3 Malignant Calcification.
    """
    lt = lesion_type.strip().lower()
    pa = pathology.strip().upper()
    if lt not in _LESION:
        raise ValueError(f"Bilinmeyen lezyon tipi: {lesion_type!r}")
    if pa not in _PATHOLOGY:
        raise ValueError(f"Bilinmeyen patoloji: {pathology!r}")
    return 2 * _LESION[lt] + _PATHOLOGY[pa]
