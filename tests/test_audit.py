"""Regression checks for archive aliases and Pillow single-frame JPEG support."""
from io import BytesIO
import json
from zipfile import ZipFile

from PIL import Image

from research.audit import audit


def test_duplicate_root_and_unreadable_file(tmp_path):
    buf = BytesIO()
    Image.new("L", (12, 10), 32).save(buf, format="JPEG")
    archive = tmp_path / "example.zip"
    with ZipFile(archive, "w") as z:
        for name in ["a/train/NORMAL/n.jpeg", "b/train/NORMAL/n.jpeg",
                     "a/train/PNEUMONIA/p.jpeg", "a/test/NORMAL/n2.jpeg"]:
            z.writestr(name, buf.getvalue())
        z.writestr("a/train/NORMAL/bad.jpeg", b"invalid fixture")
        z.writestr("__MACOSX/train/NORMAL/._n.jpeg", b"ignored")
    result = tmp_path / "out"
    audit(archive, result)
    report = json.loads((result / "audit.json").read_text())
    assert report["images"] == 3
    assert report["repeated_paths"] == 1
    assert report["extra_exact_pixel_copies"] == 2
    assert report["cross_split_exact_groups"] == 1
    assert len(report["failures"]) == 1
