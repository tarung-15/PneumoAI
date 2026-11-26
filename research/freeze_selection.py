"""Freeze development choices before calibration or independent test scoring."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score


def candidate(name, family, folder, artifact, reference):
    predictions = pd.read_csv(folder / "validation_predictions.csv").set_index("key")
    if not predictions.index.is_unique or set(predictions.index) != set(reference.index):
        raise ValueError("Validation membership mismatch")
    predictions = predictions.loc[reference.index]
    if not np.array_equal(predictions.label.to_numpy(), reference.label.to_numpy()):
        raise ValueError("Validation labels mismatch")
    score = predictions.score.to_numpy()
    if not np.isfinite(score).all() or not ((score >= 0) & (score <= 1)).all():
        raise ValueError("Invalid validation scores")
    return {
        "name": name, "family": family, "artifact": artifact.as_posix(),
        "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "bytes": artifact.stat().st_size,
        "validation_ap": float(average_precision_score(reference.label, score)),
        "validation_roc_auc": float(roc_auc_score(reference.label, score)),
        "validation_bce": float(log_loss(reference.label, score, labels=[0, 1])),
        "predictions_sha256": hashlib.sha256(
            (folder / "validation_predictions.csv").read_bytes()).hexdigest(),
    }


def choose(rows):
    best_ap = max(row["validation_ap"] for row in rows)
    tied = [r for r in rows if best_ap - r["validation_ap"] <= 0.005]
    return min(tied, key=lambda r: (r["validation_bce"], r["bytes"], r["name"]))


def freeze(artifacts, cohort, output):
    reference_path = cohort / "validation.csv"
    seal = json.loads((cohort / "seal.json").read_text())
    if hashlib.sha256(reference_path.read_bytes()).hexdigest() != seal[
            "partitions"]["validation"]["sha256"]:
        raise ValueError("Validation seal mismatch")
    reference = pd.read_csv(reference_path).set_index("key")
    definitions = [
        ("forest-v1", "forest", "forest.joblib"),
        ("cnn-v1", "cnn", "best.keras"),
        ("cnn-continued-v1", "cnn", "best.keras"),
        ("vgg-v1", "vgg16", "best.keras"),
        ("vgg-search-v1", "vgg16", "best.keras"),
    ]
    rows = [candidate(name, family, artifacts / name, artifacts / name / filename, reference)
            for name, family, filename in definitions]
    finalists = [choose([r for r in rows if r["family"] == family])
                  for family in ("forest", "cnn", "vgg16")]
    plan = {
        "policy": "AP first; within 0.005 prefer lower uncalibrated BCE, then smaller artifact",
        "policy_note": "The AP tolerance is an engineering tie rule.",
        "cohort_sha256": hashlib.sha256((cohort / "seal.json").read_bytes()).hexdigest(),
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "candidate_results": rows,
        "finalists": finalists,
        "primary": choose(finalists)["name"],
        "calibration_plan": {
            "method": "regularized logistic sigmoid on raw logits, C=1",
            "threshold": "highest score threshold with empirical calibration sensitivity >= 0.95",
            "report": "calibration fit results are apparent estimates",
        },
        "test_plan": {
            "models": "one frozen finalist per family",
            "confidence_intervals": "1000 patient-cluster bootstrap replicates, seed 2026",
            "thresholds": "freeze all calibrated transforms and thresholds before test inference",
            "post_test_tuning": "any subsequent model changes require new independent evidence",
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2)
    print(json.dumps({"primary": plan["primary"], "finalists": finalists}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("artifacts", type=Path)
    p.add_argument("cohort", type=Path)
    p.add_argument("output", type=Path)
    freeze(**vars(p.parse_args()))
