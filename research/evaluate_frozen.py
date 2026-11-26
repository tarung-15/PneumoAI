"""Calibrate frozen finalists, seal operating points, then evaluate independently."""
import argparse
import gc
import hashlib
import json
import subprocess
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.special import expit, logit
from sklearn.metrics import classification_report
from tensorflow import keras

from pneumoai_core import models as registered_models
from pneumoai_core.calibration import calibrated_scores, fit_calibration, select_threshold
from pneumoai_core.features import extract_hog
from research.evaluation_metrics import binary_metrics, patient_bootstrap


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def read_partition(cohort, part, seal):
    path = cohort / f"{part}.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != seal["partitions"][part]["sha256"]:
        raise ValueError(f"Changed {part} manifest")
    frame = pd.read_csv(path, dtype={"patient": str, "group": str})
    images = np.stack([np.load(cohort / "images" / f"{key}.npy") for key in frame.key])
    if images.shape != (len(frame), 224, 224, 1) or images.dtype != np.uint8:
        raise ValueError("Unexpected cohort input tensors")
    return frame, images


def load_finalist(row):
    path = Path(row["artifact"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError("Frozen artifact digest mismatch")
    if row["family"] == "forest":
        return joblib.load(path)
    return keras.models.load_model(
        path, compile=False,
        custom_objects={"VGGPreprocessing": registered_models.VGGPreprocessing})


def raw_logits(model, family, images):
    if family == "forest":
        positive_index = list(model.classes_).index(1)
        values = model.predict_proba(extract_hog(images))[:, positive_index]
        return logit(np.clip(values, 1e-7, 1 - 1e-7))
    outputs = []
    for start in range(0, len(images), 8):
        batch = images[start:start + 8].astype(np.float32)
        if family == "vgg16":
            batch = np.repeat(batch, 3, axis=-1)
        outputs.append(model(batch, training=False).numpy().reshape(-1))
    return np.concatenate(outputs).astype(np.float64)


def inference_timing(model, family, images):
    for i in range(3):
        raw_logits(model, family, images[i:i + 1])
    elapsed = []
    for i in range(100):
        image = images[i % len(images):i % len(images) + 1]
        start = time.perf_counter()
        raw_logits(model, family, image)
        elapsed.append((time.perf_counter() - start) * 1000)
    return {"warm_single_image_calls": 100, "median_ms": float(np.median(elapsed)),
            "p95_ms": float(np.quantile(elapsed, 0.95)),
            "scope": "resident grayscale tensor, feature/input adaptation and model; excludes HTTP and decoding"}


def run(selection, cohort, output):
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    keras.utils.set_random_seed(2026)
    tf.config.experimental.enable_op_determinism()
    plan_bytes = selection.read_bytes()
    plan = json.loads(plan_bytes)
    seal_bytes = (cohort / "seal.json").read_bytes()
    if hashlib.sha256(seal_bytes).hexdigest() != plan["cohort_sha256"]:
        raise ValueError("Frozen cohort digest mismatch")
    seal = json.loads(seal_bytes)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", {
        "selection_sha256": hashlib.sha256(plan_bytes).hexdigest(),
        "cohort_sha256": plan["cohort_sha256"],
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "confidence_interval_replicates": 1000, "bootstrap_seed": 2026,
        "primary": plan["primary"],
    })

    calibration_frame, calibration_images = read_partition(cohort, "calibration", seal)
    known_patients = set()
    for part in ("train", "validation"):
        path = cohort / f"{part}.csv"
        if hashlib.sha256(path.read_bytes()).hexdigest() != seal["partitions"][part]["sha256"]:
            raise ValueError("Changed development manifest")
        known_patients.update(pd.read_csv(path, dtype={"patient": str}).patient)
    if known_patients & set(calibration_frame.patient):
        raise ValueError("Calibration/development patient overlap")
    operating_points = {}
    for row in plan["finalists"]:
        print(f"Calibrating {row['name']}", flush=True)
        model = load_finalist(row)
        logits = raw_logits(model, row["family"], calibration_images)
        calibration = fit_calibration(logits, calibration_frame.label.to_numpy())
        score = calibrated_scores(logits, calibration)
        threshold = select_threshold(score, calibration_frame.label.to_numpy(), 0.95)
        calibration_frame.assign(raw_logit=logits, calibrated_score=score).to_csv(
            output / f"{row['name']}-calibration.csv", index=False)
        operating_points[row["name"]] = {
            "artifact_sha256": row["sha256"], "calibration": calibration,
            "threshold": threshold,
            "apparent_calibration_metrics": binary_metrics(calibration_frame.label, score, threshold),
            "calibration_images": len(calibration_frame),
            "calibration_patients": calibration_frame.patient.nunique(),
            "latency": inference_timing(model, row["family"], calibration_images),
        }
        del model
        keras.backend.clear_session()
        gc.collect()
    # Every transform and threshold is persisted before any test outcomes are read.
    write_json(output / "operating_points.json", operating_points)
    operating_digest = hashlib.sha256((output / "operating_points.json").read_bytes()).hexdigest()
    test_frame, test_images = read_partition(cohort, "test", seal)
    if set(test_frame.patient) & (known_patients | set(calibration_frame.patient)):
        raise ValueError("Test patient overlap")

    results = {}
    for row in plan["finalists"]:
        print(f"Scoring frozen test finalist {row['name']}", flush=True)
        model = load_finalist(row)
        logits = raw_logits(model, row["family"], test_images)
        operating = operating_points[row["name"]]
        scores = calibrated_scores(logits, operating["calibration"])
        threshold = operating["threshold"]
        prediction = (scores >= threshold).astype(int)
        test_frame.assign(
            raw_logit=logits, raw_score=expit(logits), calibrated_score=scores,
            prediction=prediction).to_csv(output / f"{row['name']}-test.csv", index=False)
        result = {
            "images": len(test_frame), "patients": test_frame.patient.nunique(),
            "threshold": threshold,
            "raw_at_0_5": binary_metrics(test_frame.label, expit(logits), 0.5),
            "calibrated": binary_metrics(test_frame.label, scores, threshold),
            "confidence_intervals_95": patient_bootstrap(
                test_frame.label.to_numpy(), scores, test_frame.patient.to_numpy(), threshold),
            "classification_report": classification_report(
                test_frame.label, prediction, labels=[0, 1],
                target_names=["No annotated opacity", "Lung opacity"],
                output_dict=True, zero_division=0),
            "latency": operating["latency"], "artifact_bytes": row["bytes"],
            "artifact_sha256": row["sha256"],
        }
        write_json(output / f"{row['name']}-metrics.json", result)
        results[row["name"]] = result
        del model
        keras.backend.clear_session()
        gc.collect()
    write_json(output / "results.json", {
        "primary": plan["primary"], "operating_points_sha256": operating_digest,
        "models": results,
        "limitations": [
            "Single selected source cohort; external validation remains unavailable.",
            "Patient-cluster intervals condition on the fitted model, calibration and threshold.",
            "Calibration fit metrics are apparent; independent results are in test metrics.",
            "Classification-report undefined values use zero; precision is null in core metrics when undefined.",
        ],
    })
    for name, result in results.items():
        print(name, json.dumps(result["calibrated"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("selection", type=Path)
    p.add_argument("cohort", type=Path)
    p.add_argument("output", type=Path)
    run(**vars(p.parse_args()))
