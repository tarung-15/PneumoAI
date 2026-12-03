"""Paired validation-only stress tests for the frozen VGG16 operating point."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pydicom
import tensorflow as tf
from scipy.special import expit

from pneumoai_core import models  # Register the saved preprocessing transform.
from pneumoai_core.calibration import calibrated_scores
from pneumoai_core.preprocessing import model_input


def masks():
    border = np.ones((224, 224), dtype=bool)
    border[8:-8, 8:-8] = False
    center = np.zeros_like(border)
    center[76:148, 64:160] = True
    assert border.sum() == center.sum() == 6912
    return {"border": border, "center": center}


def counts(group):
    truth = group.label.to_numpy(dtype=bool)
    pred = group.positive.to_numpy()
    return dict(exams=len(group), patients=group.patient.nunique(),
                tp=int(sum(pred & truth)), fp=int(sum(pred & ~truth)),
                tn=int(sum(~pred & ~truth)), fn=int(sum(~pred & truth)))


def run():
    cohort = Path("artifacts/rsna-v1")
    model_dir = Path("artifacts/vgg-search-v1")
    point = json.loads(Path("reports/evaluation/operating_points.json").read_text())[model_dir.name]
    path = model_dir / "best.keras"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != point["artifact_sha256"]:
        raise ValueError("Frozen checkpoint mismatch")
    model = tf.keras.models.load_model(path, compile=False)

    def logits(gray):
        batches = []
        for start in range(0, len(gray), 4):
            batch = np.stack([model_input(x, "vgg16") for x in gray[start:start+4]])
            batches.extend(model(batch, training=False).numpy().ravel())
        return np.array(batches)

    frame = pd.read_csv(cohort / "validation.csv", dtype={"patient": str})
    saved = pd.read_csv(model_dir / "validation_predictions.csv")
    assert frame.key.is_unique and saved.key.is_unique and set(frame.key) == set(saved.key)
    assert set(frame.partition) == {"validation"}
    images = np.stack([np.load(cohort / "images" / f"{k}.npy") for k in frame.key])
    raw = logits(images)
    np.testing.assert_allclose(expit(raw), saved.set_index("key").loc[frame.key, "score"],
                               atol=1e-5, rtol=1e-5)
    scores = calibrated_scores(raw, point["calibration"])
    pred = scores >= point["threshold"]
    frame["positive"] = pred
    with ZipFile("data/rsna-pneumonia-detection-challenge.zip") as archive:
        views, ages = [], []
        for key in frame.key:
            with archive.open(f"stage_2_train_images/{key}.dcm") as stream:
                ds = pydicom.dcmread(stream, stop_before_pixels=True,
                                     specific_tags=["ViewPosition", "PatientAge"])
            views.append(str(ds.ViewPosition))
            age = int(str(ds.PatientAge).strip().rstrip("Y"))
            assert 0 <= age < 18
            ages.append("0-5" if age <= 5 else "6-11" if age <= 11 else "12-17")
    frame["view"], frame["age_band"] = views, ages
    report = dict(checkpoint_sha256=digest, threshold=point["threshold"],
                  validation=counts(frame), groups={}, perturbations={})
    for column in ("view", "age_band", "source_class"):
        report["groups"][column] = {k: counts(g) for k, g in frame.groupby(column)}
    for name, mask in masks().items():
        altered = images.copy()
        for image in altered:
            image[mask] = np.median(image)
        changed = calibrated_scores(logits(altered), point["calibration"])
        delta = changed - scores
        switched = changed >= point["threshold"]
        flips = switched != pred
        grouped = pd.DataFrame({"patient": frame.patient, "flip": flips}).groupby(
            "patient").flip.agg(["sum", "size"]).to_numpy()
        rng = np.random.default_rng(42)
        resampled = grouped[rng.integers(len(grouped), size=(2000, len(grouped)))].sum(axis=1)
        interval = np.quantile(resampled[:, 0]/resampled[:, 1], [.025, .975])
        report["perturbations"][name] = dict(
            pixels=int(mask.sum()), flips=int(flips.sum()), flip_rate=float(flips.mean()),
            patient_bootstrap_95=interval.tolist(),
            positive_to_negative=int(sum(pred & ~switched)),
            negative_to_positive=int(sum(~pred & switched)),
            mean_delta=float(delta.mean()), median_abs_delta=float(np.median(abs(delta))))
    rng = np.random.default_rng(42)
    invalid = np.stack([np.zeros_like(images[0]), np.full_like(images[0], 127),
                        rng.integers(256, size=images[0].shape, dtype=np.uint8)])
    report["synthetic_non_radiographs"] = dict(zip(
        ("black", "gray", "noise"), calibrated_scores(logits(invalid), point["calibration"])))
    target = Path("reports/failure-analysis")
    target.mkdir(exist_ok=True)
    (target / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                           encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    run()
