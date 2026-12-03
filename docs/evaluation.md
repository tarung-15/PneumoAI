# Phase 10 — calibration and independent evaluation

## Objective and protocol

Measure the frozen research pipelines against the independent pediatric RSNA test partition. Model selection used training and validation only. The frozen primary choice is optimized VGG16, and forest and continued CNN are benchmark finalists. The score target is the RSNA opacity annotation. Normal images and other abnormal images without annotated opacity form the negative class.

The calibration partition has 128 images from 54 patients. The test partition has 256 images from 113 different patients. Store all calibrated transforms and operating thresholds before reading test outcomes. Any subsequent model improvements require new independent evidence.

## Metrics and mathematical intuition

Let TP and TN count correctly predicted positive and negative annotations. FP counts predicted opacities without a positive reference annotation. FN counts missed positive annotations.

| Metric | Formula or interpretation |
|---|---|
|Accuracy|(TP+TN)/N|
|Precision|TP/(TP+FP), the positive reference fraction among predicted positives|
|Recall / sensitivity|TP/(TP+FN), the fraction of reference positives recovered|
|Specificity|TN/(TN+FP), the fraction of reference negatives rejected|
|F1|2TP/(2TP+FP+FN)|
|False positive rate|FP/(TN+FP)|
|False negative rate|FN/(TP+FN)|
|ROC-AUC|Ranking of positive versus negative cases across score thresholds|
|Average precision|Precision weighted by recall increments|
|Trapezoidal PR-AUC|Area under the linearly interpolated precision-recall curve|
|Binary cross-entropy|Mean of -y log(s) -(1-y) log(1-s)|
|Brier score|Mean squared difference between score and reference label|

Undefined precision is represented by null in the core metrics. The standard classification report uses zero for undefined values and documents this convention. Average precision and trapezoidal PR-AUC can differ. [Official average-precision definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)

Training-class weights affect the fitting loss. Validation and test losses here are unweighted image-level losses. The label prevalence, acquisition mix and within-patient correlations affect interpretation.

## Calibration and operating point

A sigmoid calibrator maps raw logit z to s=1/(1+exp(-(a*z+b))). Fit a and b on calibration examples using regularized logistic regression with C=1. The implementation checks that a is positive, preserving the original class direction. The forest supplies the logit of its clipped class score; CNNs supply their saved scalar logit directly.

Calibration estimates correspondence between scores and reference frequencies within this sampled annotation task. Its fitted calibration-set metrics are apparent estimates. Independent calibration curves and losses are measured on the test set. Brier score and log loss combine reliability and discrimination, so inspect calibration-bin counts and observed frequencies alongside them. This evidence concerns the source annotation and population. [Official calibration guide](https://scikit-learn.org/stable/modules/calibration.html)

Choose the highest calibrated threshold whose empirical calibration recall is at least 0.95. With 39 reference-positive calibration images, this requires at least 38 recovered positives. The resulting calibration sensitivity is a point estimate. Its behavior on the independent test is an outcome of the experiment.

## Confidence intervals

Draw 1,000 bootstrap samples of whole patient groups, with replacement, using seed 2026. Include every selected patient's exams together, preserving serial correlation. Compute percentile intervals from the 2.5th and 97.5th percentiles. Record valid replicate counts when a metric is undefined in a bootstrap sample. These intervals condition on the frozen classifier, calibrator and threshold. Training uncertainty, calibration-fit uncertainty and future-site shift require additional evidence.

## Files and execution

pneumoai_core/calibration.py implements the reusable score transform and threshold rule. pneumoai_core/features.py holds the shared HOG transform. research/evaluation_metrics.py computes binary metrics and patient-cluster intervals. research/evaluate_frozen.py runs calibration and independent scoring. research/evaluation_report.py renders aggregate figures and private error panels. Load trusted model artifacts listed in the frozen selection file.

From the project root in PowerShell, with the verified environment:

```powershell
.\.venv\Scripts\python -m pytest -q tests/test_evaluation.py
.\.venv\Scripts\python -m research.evaluate_frozen reports/development/selection.json artifacts/rsna-v1 artifacts/evaluation-v1
.\.venv\Scripts\python -m research.evaluation_report artifacts/evaluation-v1 artifacts/rsna-v1 reports/evaluation
```

In a compatible authorized Colab environment, use the equivalent commands with `!python`. Freeze a selection file for that environment's actual trained artifacts before evaluating. Model hashes can differ across fresh training runs.

Existing output directories are protected. To regenerate plots, run only the report command against the saved predictions. A digest mismatch means the supplied artifact or manifest differs from its locked version. Preserve the records, identify the mismatch and use a coherent frozen experiment. An interrupted evaluation leaves partial logs and files. Only results.json marks completion. An exact-protocol recovery must retain the original model choices and operating decisions and document the failed attempt.

## Outputs and verification

The private evaluation directory contains protocol.json, operating_points.json, calibration and test prediction CSVs, per-model metric JSONs, results.json and error_examples.png. The report directory contains only aggregate metrics, classification reports, confusion matrices, ROC and precision-recall curves, calibration curves, occupied-bin tables and a model comparison.

The shared HOG transform was checked against all 125 recorded forest validation scores within 1e-12. Synthetic tests cover the threshold boundary, class-specific confusion counts, score calibration, undefined precision, invalid inputs and patient-cluster sampling. The evaluator checks source model hashes and manifest hashes and rejects patient intersections. Operating settings are persisted before test access.

Warm latency uses 100 single-image calls after three warm-ups. It starts from a resident 224×224 grayscale tensor and includes input adaptation or HOG feature extraction. HTTP, decoding, cold startup and target-host memory limits are separate deployment measurements. Saved artifact size includes optimizer state for the CNN training checkpoint.

## Failure review and completion criteria

Inspect false negatives, false positives and high-score mistakes against the source annotation. Keep error panels private until sample licensing and identifier review are complete. The test set measures a frozen decision; error inspection is descriptive. Record target shortfalls and cohort limits.

Verify that all three finalists have completed reports, calibration settings were sealed first, confidence intervals include patient grouping, curves match the saved predictions, all undefined values are explicit and no independent outcome changed the selection. Update the model card, dataset card, status and experiment ledger. Suggested commit: publish independent evaluation with patient-cluster intervals.

## Interview questions

**Why can high sensitivity coexist with low specificity?** Lowering the threshold recovers more reference positives while admitting more negatives as positive predictions.

**Why reserve calibration patients?** Both model fitting and hyperparameter selection learn from their respective outcomes. A separate cohort provides observations for fitting a score transform and choosing a threshold before testing.

**Why resample patients?** Repeated exams from one child share anatomy and acquisition conditions. Resampling independent image rows can understate uncertainty.

**Why can AP and ROC-AUC rank models differently?** They summarize different parts of score ordering. Precision depends on the prevalence and mix of negatives, while ROC-AUC compares positive and negative ranks.

**Can calibration establish medical correctness?** Calibration assesses score/reference correspondence in a defined sample. Clinical correctness requires a suitable clinical reference, representative populations and intended-use validation.
