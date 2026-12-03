# Independent evaluation

Generated 2026-11-26T20:35:04+05:30.

The frozen primary model is **vgg-search-v1**. It was selected using development data.
All models and calibration thresholds were frozen before test inference.
The test partition contains 256 exams from 113 patients.

| Metric | Estimate | Patient-cluster 95% interval |
|---|---:|---:|
| Accuracy | 0.4727 | 0.3701–0.5714 |
| Precision | 0.3592 | 0.2090–0.4967 |
| Recall / sensitivity | 0.9610 | 0.8776–1.0000 |
| Specificity | 0.2626 | 0.1878–0.3491 |
| F1 | 0.5230 | 0.3398–0.6588 |
| ROC-AUC | 0.7816 | 0.6566–0.8563 |
| Average precision | 0.5744 | 0.3279–0.7506 |
| Trapezoidal PR-AUC | 0.5678 | 0.3095–0.7424 |
| False positive rate | 0.7374 | 0.6509–0.8122 |
| False negative rate | 0.0390 | 0.0000–0.1224 |
| Calibrated test log loss | 0.5205 | 0.4307–0.6196 |
| Brier score | 0.1735 | 0.1390–0.2083 |

Confusion counts are TP 74, TN 47, FP 132 and FN 3.
The calibration-selected score threshold is 0.086498.
Raw test log loss is 0.5395.
Warm CPU single-image p95 is 578.27 ms across 100 calls.
That timing starts with a resident 224×224 tensor and includes input adaptation or HOG. Image decoding, HTTP, cold startup and hosted service limits require separate measurements.

## Experimental goals

| Metric | Goal | Observed | Cohort result |
|---|---:|---:|---|
| Accuracy | 0.90 | 0.4727 | Below goal |
| Precision | 0.90 | 0.3592 | Below goal |
| Recall / sensitivity | 0.95 | 0.9610 | Reached |
| F1 | 0.90 | 0.5230 | Below goal |
| ROC-AUC | 0.95 | 0.7816 | Below goal |
| Specificity | 0.85 | 0.2626 | Below goal |

These are research goals. Clinical acceptance requires separate intended-use validation.

## Interpretation and limits

The target is a radiographic opacity annotation associated with possible pneumonia. Positive and negative model outputs describe that annotation task.
The negative class includes both normal and other abnormal exams.
The operating point targets empirical calibration sensitivity of at least 0.95. Its test sensitivity and specificity are measured independently here.
No model or threshold was selected using these test outcomes. Further model changes require new independent evidence.
The 1,000-replicate intervals resample whole patients and preserve their serial exams. They condition on the fitted model, calibrator and threshold. They do not quantify model-training variation or future-hospital performance.
The calibration partition contains 128 images from 54 patients. Its fit metrics are apparent estimates and are stored separately in operating_points.json.
Training coverage is concentrated in older children, with only 48 training images at ages 1–5. External-site validation and prospective clinical validation remain pending.
An opacity annotation and a calibrated research score cannot establish a clinical cause or guide treatment.

## Files and definitions

[All metrics and intervals](results.json) · [Frozen operating settings](operating_points.json) · [Model comparison](model_comparison.csv) · [ROC](roc.png) · [Precision-recall](precision_recall.png)
Per-model confusion and calibration figures accompany these files. Calibration-bin tables include the sample count in every occupied bin. Private error panels remain under artifacts/.
Average precision weights precision by recall increments. The trapezoidal PR-AUC uses linear interpolation, so these summaries can differ. [Scikit-learn metric definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)
Brier score and log loss measure both score reliability and discrimination. Interpret them alongside the independent calibration curves and bin counts. [Scikit-learn calibration guide](https://scikit-learn.org/stable/modules/calibration.html)
