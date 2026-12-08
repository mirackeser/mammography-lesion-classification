import pytest

from src.data.labels import CLASS_NAMES, label_from


def test_label_from_maps_all_classes():
    assert [label_from("mass", "BENIGN"), label_from("mass", "MALIGNANT"),
            label_from("calc", "BENIGN"), label_from("calc", "MALIGNANT")] == [0, 1, 2, 3]
    assert label_from("calc", "BENIGN_WITHOUT_CALLBACK") == 2
    assert label_from(" Mass ", "malignant\n") == 1
    with pytest.raises(ValueError):
        label_from("mass", "UNKNOWN")
    with pytest.raises(ValueError):
        label_from("cyst", "BENIGN")


def test_class_names_fixed_order():
    assert CLASS_NAMES == ["Benign Mass", "Malignant Mass", "Benign Calcification", "Malignant Calcification"]
