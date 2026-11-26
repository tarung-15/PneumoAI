"""Audit the private release and emit aggregate counts without reading test labels."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError

from research.pedicxr_preflight import check_release, study_files


def inspect_image(path):
    if path.stat().st_size > 128 * 1024 ** 2:
        raise ValueError("file size")
    ds = pydicom.dcmread(path)
    rows, cols = int(ds.Rows), int(ds.Columns)
    if min(rows, cols) < 1 or rows * cols > 32_000_000:
        raise ValueError("pixel dimensions")
    mode = str(ds.PhotometricInterpretation)
    if (mode not in {"MONOCHROME1", "MONOCHROME2"} or int(ds.SamplesPerPixel) != 1
            or int(ds.get("NumberOfFrames", 1)) != 1 or ds.BitsAllocated not in (8, 16)):
        raise ValueError("unsupported pixel encoding")
    pixels = ds.pixel_array
    if pixels.shape != (rows, cols):
        raise ValueError("unexpected decoded shape")
    # Canonical signed integer representation compares equal samples across byte orders.
    digest = hashlib.sha256(f"{rows},{cols}:".encode())
    digest.update(np.ascontiguousarray(pixels, dtype="<i4"))
    return rows, cols, mode, str(ds.file_meta.TransferSyntaxUID), digest.hexdigest()


def audit(root, expected_counts=(7728, 1397)):
    inventory = check_release(root, expected_counts)
    report = {"inventory": inventory, "splits": {}}
    seen = defaultdict(set)
    for split in ("train", "test"):
        failures, modes, syntaxes, hashes = Counter(), Counter(), Counter(), Counter()
        widths, heights = [], []
        for path in study_files(root / split):
            try:
                h, w, mode, syntax, digest = inspect_image(path)
            except (InvalidDicomError, OSError, AttributeError, KeyError, RuntimeError,
                    NotImplementedError, TypeError, ValueError) as exc:
                failures[type(exc).__name__] += 1
                continue
            heights.append(h)
            widths.append(w)
            modes[mode] += 1
            syntaxes[syntax] += 1
            hashes[digest] += 1
            seen[digest].add(split)
        report["splits"][split] = {
            "decoded": len(widths), "failures_by_type": dict(failures),
            "width_range": [min(widths), max(widths)] if widths else [],
            "height_range": [min(heights), max(heights)] if heights else [],
            "photometric_modes": dict(modes), "transfer_syntaxes": dict(syntaxes),
            "extra_identical_pixel_arrays": sum(n - 1 for n in hashes.values()),
        }
    report["cross_split_identical_pixel_groups"] = sum(len(s) > 1 for s in seen.values())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    result = audit(parser.parse_args().root)
    print(json.dumps(result, indent=2))
    if result["cross_split_identical_pixel_groups"] or any(
        r["failures_by_type"] for r in result["splits"].values()
    ):
        raise SystemExit(1)
