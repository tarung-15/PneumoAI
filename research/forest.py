"""Fit a HOG forest baseline using training and validation partitions only."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from skimage.feature import hog


def run(cohort, output):
    output.mkdir(parents=True, exist_ok=False)
    frames, features = {}, {}
    for part in ("train", "validation"):
        frame = pd.read_csv(cohort / f"{part}.csv")
        frames[part] = frame
        features[part] = np.stack([
            hog(np.load(cohort / "images" / f"{key}.npy")[..., 0] / 255.,
                orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
            for key in frame.key
        ])
    results = []
    best = -1
    for depth in (8, None):
        for leaf in (2, 5):
            model = RandomForestClassifier(
                n_estimators=300, max_depth=depth, min_samples_leaf=leaf,
                class_weight="balanced", random_state=42, n_jobs=2)
            model.fit(features["train"], frames["train"].label)
            score = model.predict_proba(features["validation"])[:, 1]
            ap = average_precision_score(frames["validation"].label, score)
            results.append(dict(depth=depth, leaf=leaf, validation_average_precision=ap,
                                validation_roc_auc=roc_auc_score(frames["validation"].label, score)))
            if ap > best:
                best = ap
                joblib.dump(model, output / "forest.joblib")
                frames["validation"].assign(score=score).to_csv(
                    output / "validation_predictions.csv", index=False)
    (output / "trials.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cohort", type=Path)
    p.add_argument("output", type=Path)
    run(**vars(p.parse_args()))
