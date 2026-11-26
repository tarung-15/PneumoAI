# PneumoAI model card — development

Intended use is educational research on approved de-identified pediatric frontal radiographs. The active target is RSNA Lung Opacity, a radiologist-defined image finding associated with possible pneumonia. Normal and other abnormal radiographs without annotated lung opacity are negative. The active sample is 1,276 exams from 561 NIH patients under 18. Grouped development and test partitions were sealed before fitting.

## Executed development experiments

| Model | Validation average precision | Validation ROC-AUC |
|---|---:|---:|
| HOG + Random Forest | 0.696272 | 0.833845 |
| Custom CNN, 12 epochs, seed 42 | 0.491698 | 0.735565 |
| Frozen VGG16 | 0.687963 | 0.798833 |
| Fine-tuned VGG16 | 0.707518 | 0.801290 |

Validation has 125 images from 59 patients. The models were selected using these same validation outcomes, so these figures are development comparisons. The CNN has 102,033 parameters, uses model-owned 1/255 rescaling, and returns a scalar logit. Sigmoid converts the logit to an uncalibrated model score. Training lasted 444.79 seconds on the Windows CPU environment. The saved training checkpoint is 1,313,231 bytes and includes training state.

VGG16 transfer learning and block5 fine-tuning completed. The selected VGG development export has 14,715,201 parameters, is 58,950,413 bytes and passed the raw-input versus cached-feature reload check. A primary development model was frozen in phase 9; calibration and independent evaluation follow that decision. Repeated seeds, operating threshold, calibration, final independent evaluation and latency benchmarks remain pending. The test partition contains 256 exams from 113 different patients and remains reserved.

## Limitations

The model learns a radiographic annotation from a selected dataset. It cannot establish the clinical cause of an opacity. Age, acquisition view, other disease, scanner and hospital shifts can alter performance. Serial exams cause correlation within patients. Confidence intervals should resample patients. Shortcut checks, high-confidence error review and external validation remain necessary.

Before release record artifact digest, transform contract, seed and source revision, calibrated operating point, uncertainty policy, independent confusion counts and intervals, measured latency and memory, model size and representative failures. Any Grad-CAM must identify the CNN generating it. Public sample approval and deployment remain pending.

## Phase 9 update

The continued CNN now has validation AP 0.605911 and ROC-AUC 0.811425. The optimized VGG16 has AP 0.710850, ROC-AUC 0.813882 and BCE 0.509929. Its SHA-256 is 3a59a9f969bbe5926192e9f9be4f5bc0a4adf7d5f45ec086568ccf2dcb51740e. A four-setting frozen-head grid used two seeds per setting. A two-seed augmentation comparison produced a lower mean AP and remained unselected. Fine-tuning uses the predeclared seed-42 representative.

Development selection is frozen with optimized VGG16 as the primary model. Forest and continued CNN remain benchmark finalists. Source hashes and the selection rule are recorded in reports/development/selection.json. The current active training population contains only 48 images from ages 1–5. Single-site data, a small validation set and limited repeat fine-tuning evidence constrain the choice. Calibration and independent test outcomes remain pending at this milestone.
