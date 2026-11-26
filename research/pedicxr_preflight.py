"""Check the official PediCXR release locally without examining test outcomes."""
import argparse
import json
from pathlib import Path

import pandas as pd


def study_files(folder):
    files = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in {"", ".dicom", ".dcm"} and not p.name.startswith(".")]
    return files


def study_ids(folder):
    files = study_files(folder)
    ids = {p.stem for p in files}
    if not files or len(ids) != len(files):
        raise ValueError("Missing studies or repeated image identifiers within a split")
    return ids


def check_release(root, expected_counts=(7728, 1397)):
    splits = {}
    for name, expected in zip(("train", "test"), expected_counts):
        ids = study_ids(root / name)
        matches = list(root.rglob(f"image_labels_{name}.csv"))
        if len(matches) != 1:
            raise ValueError(f"Expected one image_labels_{name}.csv")
        # Inspect only identifier coverage. The official test outcomes remain sealed.
        rows = pd.read_csv(matches[0], usecols=["image_id"], dtype=str)
        if rows.image_id.isna().any() or set(rows.image_id) != ids:
            raise ValueError(f"{name} annotation/image identifiers disagree")
        if len(ids) != expected:
            raise ValueError(f"Expected {expected} distinct studies in {name}")
        splits[name] = ids
    if splits["train"] & splits["test"]:
        raise ValueError("Study identifier overlaps the official partitions")
    return {f"{name}_studies": len(ids) for name, ids in splits.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Private directory containing train/ and test/")
    print(json.dumps(check_release(parser.parse_args().root), indent=2))
