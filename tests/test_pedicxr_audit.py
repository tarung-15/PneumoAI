import numpy as np
import pandas as pd
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

from research.pedicxr_audit import audit


def synthetic_dicom(path, mode):
    meta = Dataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(path, {}, file_meta=meta, preamble=bytes(128))
    ds.Rows, ds.Columns = 3, 4
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = mode
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit, ds.PixelRepresentation = 15, 0
    ds.PixelData = np.arange(12, dtype="<u2").tobytes()
    ds.save_as(path, enforce_file_format=True)


def test_audit_detects_duplicate_pixels_and_invalid_file(tmp_path):
    for split, mode in [("train", "MONOCHROME2"), ("test", "MONOCHROME1")]:
        folder = tmp_path / split
        folder.mkdir()
        synthetic_dicom(folder / f"{split}.dcm", mode)
        pd.DataFrame({"image_id": [split]}).to_csv(
            tmp_path / f"image_labels_{split}.csv", index=False)
    result = audit(tmp_path, (1, 1))
    assert result["cross_split_identical_pixel_groups"] == 1
    assert result["splits"]["test"]["photometric_modes"] == {"MONOCHROME1": 1}
    (tmp_path / "test/test.dcm").write_bytes(b"invalid synthetic record")
    result = audit(tmp_path, (1, 1))
    assert result["splits"]["test"]["failures_by_type"] == {"InvalidDicomError": 1}
