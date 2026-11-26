"""Prepare the pediatric challenge cohort before any fitting or augmentation."""
import argparse
import hashlib
import io
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pydicom
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from pneumoai_core.preprocessing import prepare
from research.rsna_feasibility import pediatric_studies


def build(archive, mapping, output):
    if output.exists():
        raise FileExistsError("Existing cohort: use its seal or choose a fresh directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "cohort"
        images = stage / "images"
        images.mkdir(parents=True)
        rows, descriptors = [], []
        with ZipFile(archive) as z:
            for key, patient, label, member in pediatric_studies(archive, mapping):
                ds = pydicom.dcmread(io.BytesIO(z.read(member)))
                pixels = ds.pixel_array
                if (pixels.dtype != np.uint8 or pixels.shape != (1024, 1024)
                        or ds.PhotometricInterpretation != "MONOCHROME2"
                        or float(ds.get("RescaleSlope", 1)) != 1
                        or float(ds.get("RescaleIntercept", 0)) != 0):
                    raise ValueError("Unexpected display encoding; review the cohort")
                if label not in {"Lung Opacity", "Normal", "No Lung Opacity / Not Normal"}:
                    raise ValueError("Unknown challenge class")
                image = Image.fromarray(pixels)
                buffer = io.BytesIO()
                image.save(buffer, format="PNG", compress_level=1)
                tensor, _ = prepare(buffer.getvalue())
                np.save(images / f"{key}.npy", tensor.astype(np.uint8))
                patch = np.asarray(image.resize((48, 48), Image.Resampling.LANCZOS),
                                   dtype=np.float32).flatten()
                patch -= patch.mean()
                descriptors.append(patch / max(np.linalg.norm(patch), 1e-8))
                rows.append(dict(key=key, patient=patient, source_class=label,
                                 label=int(label == "Lung Opacity"),
                                 pixels=hashlib.sha256(pixels).hexdigest()))
        data = pd.DataFrame(rows)
        if data.groupby("pixels").label.nunique().max() > 1:
            raise ValueError("Contradictory labels for identical pixels")
        # Conservatively group highly similar acquisitions even if identities differ.
        descriptors = np.stack(descriptors)
        pairs = np.argwhere(np.triu(descriptors @ descriptors.T >= 0.98, k=1))
        parent = {p: p for p in data.patient}

        def root(p):
            while p != parent[p]:
                parent[p] = parent[parent[p]]
                p = parent[p]
            return p

        for group in data.groupby("pixels").patient:
            patients = group[1].tolist()
            for p in patients:
                parent[root(p)] = root(patients[0])
        for i, j in pairs:
            parent[root(data.patient.iat[i])] = root(data.patient.iat[j])
        data["group"] = data.patient.map(root)
        distinct = data.sort_values("key").drop_duplicates("pixels").reset_index(drop=True)
        # Fixed before fitting: 60% training, 10% validation, 10% calibration, 20% test.
        folds = StratifiedGroupKFold(10, shuffle=True, random_state=42)
        for fold, (_, ix) in enumerate(folds.split(distinct, distinct.label, distinct.group)):
            part = {0: "test", 1: "test", 2: "validation", 3: "calibration"}.get(fold, "train")
            distinct.loc[ix, "partition"] = part
        for column in ["group", "patient", "pixels"]:
            if distinct.groupby(column).partition.nunique().max() != 1:
                raise RuntimeError(f"Overlap in {column}")
        if (distinct.groupby("partition").label.nunique() != 2).any():
            raise RuntimeError("Single-class partition")
        seal = dict(seed=42, decoded=len(rows), patients=data.patient.nunique(),
                    exact_extra=len(rows)-len(distinct), similarity_pairs=len(pairs),
                    partitions={})
        for part, frame in distinct.groupby("partition"):
            path = stage / f"{part}.csv"
            frame.to_csv(path, index=False)
            seal["partitions"][part] = dict(images=len(frame), patients=frame.patient.nunique(),
                                            positive=int(frame.label.sum()),
                                            sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        for name, path in [("archive", archive), ("mapping", mapping)]:
            with path.open("rb") as stream:
                seal[name+"_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        (stage / "seal.json").write_text(json.dumps(seal, indent=2), encoding="utf-8")
        stage.rename(output)
        print(json.dumps(seal, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("archive", "mapping", "output"):
        p.add_argument(name, type=Path)
    build(**vars(p.parse_args()))
