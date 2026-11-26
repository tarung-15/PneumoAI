import numpy as np
import pytest

from pneumoai_core.calibration import calibrated_scores, fit_calibration, select_threshold
from research.evaluation_metrics import binary_metrics, patient_bootstrap


def test_operating_point_and_confusion_metrics():
    labels = np.array([1, 1, 1, 1, 0, 0])
    scores = np.array([0.1, 0.4, 0.8, 0.8, 0.15, 0.5])
    threshold = select_threshold(scores, labels, sensitivity=0.75)
    assert threshold == 0.4
    result = binary_metrics(labels, scores, threshold)
    assert (result["tp"], result["tn"], result["fp"], result["fn"]) == (3, 1, 1, 1)
    assert result["recall"] == 0.75
    assert result["specificity"] == 0.5
    assert binary_metrics(labels, scores, np.nextafter(threshold, 1))["recall"] < 0.75


def test_calibration_formula_and_positive_direction():
    expected = np.array([0.047425873, 0.268941421, 0.731058579])
    actual = calibrated_scores([-1, 0, 1], {"slope": 2, "intercept": -1})
    np.testing.assert_allclose(actual, expected, atol=1e-8)
    calibration = fit_calibration([-2, -1, 1, 2], [0, 0, 1, 1])
    assert calibration["slope"] > 0
    with pytest.raises(ValueError, match="both classes"):
        fit_calibration([-2, -1], [0, 0])


def test_bootstrap_keeps_each_patients_mixed_class_exams_together():
    result = patient_bootstrap(
        [0, 1, 0, 1], [0.1, 0.9, 0.1, 0.9], ["a", "a", "b", "b"], 0.5,
        replicates=20)
    assert result["roc_auc"] == {"lower": 1.0, "upper": 1.0, "valid_replicates": 20}


def test_undefined_precision_is_explicit():
    result = binary_metrics([0, 1], [0.1, 0.2], 0.9)
    assert result["precision"] is None
    assert result["recall"] == 0


@pytest.mark.parametrize("labels,threshold", [([0, 0.5], 0.5), ([0, 1], np.nan)])
def test_invalid_labels_or_threshold_are_rejected(labels, threshold):
    with pytest.raises(ValueError, match="Invalid binary"):
        binary_metrics(labels, [0.1, 0.9], threshold)
