"""Score calibration and an empirical research operating point."""
import math

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression


def fit_calibration(logits, labels):
    logits = np.asarray(logits, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    if (len(logits) != len(labels) or not np.isfinite(logits).all()
            or set(np.unique(labels)) != {0, 1}):
        raise ValueError("Calibration requires finite logits and both classes")
    fitted = LogisticRegression(C=1.0, max_iter=1000)
    fitted.fit(logits[:, None], labels)
    slope = float(fitted.coef_[0, 0])
    if slope <= 0:
        raise ValueError("Calibration reverses score direction; review development evidence")
    return {"method": "logistic_sigmoid", "slope": slope,
            "intercept": float(fitted.intercept_[0]), "C": 1.0}


def calibrated_scores(logits, calibration):
    return expit(np.asarray(logits, dtype=np.float64) * calibration["slope"]
                 + calibration["intercept"])


def select_threshold(scores, labels, sensitivity=0.95):
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    if (len(scores) != len(labels) or not np.isfinite(scores).all()
            or not ((scores >= 0) & (scores <= 1)).all()
            or set(np.unique(labels)) != {0, 1} or not 0 < sensitivity <= 1):
        raise ValueError("Threshold selection requires both classes and valid scores")
    positive = np.sort(scores[labels == 1])
    required = math.ceil(sensitivity * len(positive))
    return float(positive[len(positive) - required])
