import pandas as pd
import pytest

from research.pedicxr_preflight import check_release


def test_preflight_checks_release_membership(tmp_path):
    for name, image_id in [("train", "a"), ("test", "b")]:
        directory = tmp_path / name
        directory.mkdir()
        (directory / f"{image_id}.dicom").touch()
        pd.DataFrame({"image_id": [image_id]}).to_csv(
            tmp_path / f"image_labels_{name}.csv", index=False)
    assert check_release(tmp_path, (1, 1)) == {"train_studies": 1, "test_studies": 1}
    (tmp_path / "test/b.dicom").rename(tmp_path / "test/a.dicom")
    with pytest.raises(ValueError, match="disagree"):
        check_release(tmp_path, (1, 1))
    pd.DataFrame({"image_id": ["a"]}).to_csv(tmp_path / "image_labels_test.csv", index=False)
    with pytest.raises(ValueError, match="overlaps"):
        check_release(tmp_path, (1, 1))
