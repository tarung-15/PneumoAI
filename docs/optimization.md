# Phase 9 — bounded hyperparameter optimization

## Objective

Improve the VGG16 development experiment and measure how sensitive frozen-head results are to initialization and training order. The source task remains pediatric RSNA lung-opacity classification. All fitting uses the sealed training partition, and all checkpoint and configuration choices use the sealed validation partition.

## Concepts and decisions

A parameter is learned from gradients, such as a convolution kernel or dense-layer coefficient. A hyperparameter controls the training procedure, such as learning rate, dropout rate or maximum epoch count. Searching many settings against a small validation set can overfit that set. Predeclare a limited grid and preserve every trial, including poor results.

The grid compares head learning rates 0.001 and 0.0003 and dropout rates 0.2 and 0.4. Each of the four configurations runs at seeds 42 and 73, for eight head trials. Every trial has a 20-epoch cap with patience four and uses training-class weights. The ranking criterion is mean validation average precision across the two seeds. Exact ties prefer the smaller learning rate and then the larger dropout. Seed variation describes the head stage only.

A larger learning rate changes the dense coefficients faster and may overshoot a useful solution. A smaller rate can converge too slowly under a short budget. Dropout masks part of the 512-feature vector during fitting. A rate of 0.4 masks 40% of features, so stronger regularization can help with limited examples or prevent the head from fitting useful information.

After grid selection, compare the chosen configuration against a version with one fixed augmented training view per image added to the original views. Rotation is within four degrees, translation within 2% per axis and contrast within 5%. Preserve laterality and avoid image flipping. The augmentation comparison uses the same two seeds. Require at least 0.01 improvement in mean validation AP to select it. This engineering rule limits changes for very small observed gains; it does not establish statistical significance.

The representative head uses seed 42, fixed before outcomes. Its final VGG block is then fine-tuned for up to four epochs at 0.00001. Retain the better frozen or fine-tuned checkpoint by validation AP. Repeating this fine-tuning stage across seeds remains a research limitation. Reusing fixed lower-layer features is valid because the lower layers remain frozen and augmented images have their own features extracted.

## Tools and files

Use the project Python environment, TensorFlow/Keras, NumPy, pandas, OpenCV, Matplotlib and scikit-learn. research/optimize_vgg.py orchestrates the bounded search. research/deep_training.py supplies guarded development loading, class weighting, seeded dataset iteration and callbacks. The original research/vgg_transfer.py supplies feature extraction and branch construction.

## Execution

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python -m pytest -q tests/test_training_partitions.py
.\.venv\Scripts\python -m research.optimize_vgg artifacts/rsna-v1 artifacts/vgg-search-v1
```

In a compatible authorized Colab runtime:

```python
!python -m research.optimize_vgg artifacts/rsna-v1 artifacts/vgg-search-colab-v1
```

Use a fresh output directory per experiment. The script rejects an existing directory to preserve the previous record. Native Windows runs use CPU. Configs include the code revision, script digest, cohort-seal digest and library versions.

## Expected outputs and verification

The output directory contains config.json, trials.json, per-trial metrics and histories, head_search_summary.csv, augmentation_review.png, full frozen and fine-tuned Keras exports, selected best.keras, validation_predictions.csv and metrics.json. Learning curves record each stage. Private sample montages and image-level predictions stay under ignored artifacts/.

Verify deterministic iteration with the dataset-seed test and reject augmentation on a validation dataset. Verify the completed export against raw-image predictions and cached-branch predictions. Check all trials against the predeclared count and settings. Confirm that the actual metrics file exists before reporting completion. A TensorFlow startup message on stderr can cause PowerShell pipelines with ErrorActionPreference Stop to terminate; redirect diagnostics to a separate file when capturing long runs.

## Failure review

A higher validation score can result from selecting among many noisy estimates. Keep the final test sealed and report the number of searches. Similar scores from two seeds do not establish robustness across hospitals or patient groups. Augmentation can change clinically relevant geometry or create border signals, so inspect the paired local montage and perform acquisition-shortcut testing later. A declining training loss with a weak validation ranking can indicate overfitting, shift or inadequate optimization. Retain the forest comparator and avoid changing the test set to improve reported results.

## Completion checklist and commit

Confirm all ten head trials, the augmentation decision, the four-epoch fine-tuning budget, model reload parity, actual validation predictions and the aggregate search report. Freeze the search outcome before opening calibration data. Update EXPERIMENTS.md, MODEL_CARD.md and PROJECT_STATUS.md. Suggested commit: record bounded VGG optimization and augmentation comparison.

## Interview questions

**Why average over two seeds?** Random initialization, dropout and minibatch order can change a fitted head. Averaging reduces dependence on one such outcome, while two seeds still provide limited evidence.

**Why preserve a fixed representative seed?** Choosing whichever seed scored highest introduces an additional selection step. Fixing the representative before outcomes makes that decision reproducible.

**Why keep calibration separate?** Hyperparameter selection learns from validation outcomes. A separate group of patients can estimate score calibration and an operating threshold after that selection is complete. The independent test then evaluates the frozen decision.

## Executed outcome

All eight grid trials and both augmentation trials completed. The best grid setting had head LR 0.001 and dropout 0.4, with two-seed mean AP 0.644942. The augmented version had mean AP 0.622334, so augmentation remained unselected. Four fine-tuning epochs produced validation AP 0.710850, ROC-AUC 0.813882 and BCE 0.509929. Full-export versus cached-branch parity passed. The entire VGG search and final fine-tuning took 1,130.07 seconds on CPU.

The CNN continuation used a fixed eight-epoch cap, seed 42, LR 0.000125, no augmentation and fresh Adam state initialized from the earlier checkpoint weights. It reached validation AP 0.605911 and ROC-AUC 0.811425 in 234.16 seconds. Its predictions and curves are stored in artifacts/cnn-continued-v1 locally. The complete training budgets and pretraining differ across pipelines.

research/freeze_selection.py validated membership, labels and finite score ranges for every candidate, recomputed the selection metrics and bound the choices to artifact digests. The primary development choice is vgg-search-v1. Forest and continued CNN remain frozen benchmark finalists. The decision file is reports/development/selection.json. The higher VGG AP and higher forest ROC-AUC describe different ranking criteria; the small validation cohort limits confidence in their relative generalization.

The complete existing suite passed ten tests, and an additional selection-policy test passed. NumPy/Keras serialization deprecation warnings remain recorded. Calibration and independent final testing follow this frozen selection.
