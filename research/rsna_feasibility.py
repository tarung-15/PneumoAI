"""Measure pediatric feasibility using RSNA training headers and official NIH linkage."""
import argparse
import csv
import json
import re
import warnings
from collections import Counter, defaultdict
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import pydicom


def pediatric_studies(archive, mapping):
    groups = {}
    for row in json.loads(mapping.read_text(encoding="utf-8-sig")):
        match = re.fullmatch(r"(\d{8})_\d+\.png", row["img_id"])
        if not match:
            raise ValueError("Unrecognized NIH image filename")
        key = row["subset_img_id"]
        if key in groups and groups[key] != match[1]:
            raise ValueError("Conflicting patient linkage")
        groups[key] = match[1]

    with ZipFile(archive) as z:
        with z.open("stage_2_detailed_class_info.csv") as stream:
            labels = {}
            for row in csv.DictReader(TextIOWrapper(stream)):
                key, label = row["patientId"], row["class"]
                if key in labels and labels[key] != label:
                    raise ValueError("Conflicting image class")
                labels[key] = label
        train = {Path(n).stem: n for n in z.namelist()
                 if n.startswith("stage_2_train_images/") and n.endswith(".dcm")}
        if labels.keys() != train.keys() or train.keys() - groups.keys():
            raise ValueError("Incomplete image, label or patient mapping")
        for key, member in train.items():
            with z.open(member) as stream, warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning, module="pydicom")
                age = str(pydicom.dcmread(stream, stop_before_pixels=True,
                                         specific_tags=["PatientAge"]).PatientAge).strip()
            match = re.fullmatch(r"(\d+)([YMWD]?)", age)
            if not match:
                raise ValueError("Unrecognized age encoding")
            years = int(match[1]) / {"": 1, "Y": 1, "M": 12, "W": 52.18, "D": 365.25}[match[2]]
            if years < 18:
                yield key, groups[key], labels[key], member


def audit(archive, mapping):
    counts = Counter()
    patients = defaultdict(set)
    pediatric = set()
    for _, patient, label, _ in pediatric_studies(archive, mapping):
        counts[label] += 1
        patients[label].add(patient)
        pediatric.add(patient)
    with ZipFile(archive) as z:
        total = sum(n.startswith("stage_2_train_images/") and n.endswith(".dcm")
                    for n in z.namelist())
    return {"training_images": total, "pediatric_images": sum(counts.values()),
            "pediatric_patients": len(pediatric), "images_by_class": dict(counts),
            "patients_by_class_nonexclusive": {k: len(v) for k, v in patients.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("mapping", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))
