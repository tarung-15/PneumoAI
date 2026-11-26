# Project status — 2026-11-26

## Active research task

PneumoAI predicts the RSNA radiographic lung-opacity annotation in patients under 18. Normal and other abnormal images without annotated opacity form the negative class. The task is an educational research comparison. Source clinical diagnoses are unavailable.

## Verified milestones

| Phase | Evidence |
|---|---|
|1 — Requirements|Architecture, public sample policy, risk register and release criteria documented.|
|2 — Environment and GitHub|Windows Python 3.11 and Linux Docker synthetic runtime checks passed. Platform locks recorded. Public repository is github.com/tarung-15/PneumoAI.|
|3 — Fundamentals|Convolution and chain-rule example executed, with the expected gradient and loss reduction.|
|4 — Dataset audit|Kaggle review retained as historical evidence. Active RSNA pediatric cohort has 1,276 decoded images from 561 linked NIH patients.|
|5 — Preprocessing and split|224×224 tensors, immutable manifests and patient grouping verified. Train 767 images/335 patients, validation 125/59, calibration 128/54 and test 256/113.|
|6 — Random Forest|Four HOG/forest trials completed. Best validation AP 0.696272 and ROC-AUC 0.833845.|
|7 — Custom CNN|12 epochs completed. Validation AP 0.491698, ROC-AUC 0.735565, BCE 0.541308. Checkpoint and curves saved locally.|
|8 — VGG16|Frozen head fitted for 20 epochs; block5 fine-tuned for four epochs at LR 0.00001. Fine-tuned validation AP 0.707518 and ROC-AUC 0.801290. Exported full model passes raw-image versus cached-path reload comparison.|
|9 — Optimization|Eight VGG head-grid trials, two augmentation trials, bounded fine-tuning and an eight-epoch CNN continuation completed. Optimized VGG AP 0.710850/ROC-AUC 0.813882; continued CNN AP 0.605911/ROC-AUC 0.811425. Primary choice and artifact hashes frozen in reports/development/selection.json.|
|10–12 — Research follow-up|Calibration, independent evaluation, Grad-CAM and failure analysis pending.|
|13–20 — Application and release|Django/React implementation, full-stack checks, production containers, CI/CD, public deployment and final portfolio materials pending.|

The complete local suite passed 11 tests in 26.92 seconds after phase 9. NumPy/Keras emitted deprecation warnings during the serialization test; outputs still matched the saved model. Initial CNN and VGG runs use seed 42 with no augmentation. A selected model and calibrated operating threshold have not been released. The 256-image test partition remains reserved for frozen evaluation.

VGG16's full selected development model has 14,715,201 parameters and is 58,950,413 bytes. The complete transfer run took 525.51 seconds on CPU, including 233.50 seconds caching lower-layer features. It is stored at artifacts/vgg-v1/best.keras. The custom CNN is at artifacts/cnn-v1/best.keras. These private artifact directories are excluded from Git.

The training notebook has been generated but has not run in hosted Colab. Windows real-data experiments are recorded. No public samples have been approved and no public prediction service is deployed. Phase 8 aggregate reports contain no patient identifiers.

Phase 9 verification completed with 11 passing tests. The primary model is frozen as vgg-search-v1. Calibration and test inference have not started.
