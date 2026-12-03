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
|10 | Frozen calibration and independent internal evaluation completed for three models. |
|11 | Grad-CAM verified on four validation outcomes. See [the review guide](docs/gradcam.md). |
|12 | Border masking changed 10 of 125 validation decisions and equal-area center masking changed 30. VGG16 flagged all 30 reference-negative AP exams and 31 of 58 reference-negative PA exams. Blank and noise images also exceeded the threshold. The public prototype requires approved sample IDs. [Failure analysis](reports/failure-analysis/README.md) |
|13 | The five Django REST endpoints passed a loopback HTTP check with the frozen VGG16 checkpoint and a temporary private validation sample. The returned calibrated score matched the saved prediction and all three PNG panels decoded. The public catalog has zero approved samples. [API setup and verification](docs/api.md) |
|14 | Eight responsive React views implemented and production build verified. |
|15 | The eight-view React workspace builds with Vite and Bootstrap. A headless Edge check exercised desktop navigation and a 390-pixel mobile layout, the empty catalog, and gallery-to-prediction navigation with a temporary private fixture. The real Django/VGG16 response matched the displayed saved validation score to four decimal places. Original, heatmap and overlay rendered at 224 by 224. [Workspace guide](docs/frontend.md) |
|16 | All 33 tests passed. The release checks cover sample approval, metadata removal, error-log privacy, recovery, CORS and simulated HTTPS. PyPI returned no active advisories for 65 distinct pins across the two Python locks. npm audit and pip check passed. [Release verification](docs/release-verification.md) |
|17 | Both Docker images built. The Linux backend passed all 33 tests. The loopback Compose stack served all five endpoints and four private validation predictions with decodable 224 by 224 PNG panels. Observed model and Grad-CAM times were 516 to 716 ms for those four requests. This is a functional check on the local CPU. GitHub Actions verification and tag-gated package publication are configured. |
|18 | Public deployment deferred for owner review of the local demo. |
|19-20 | Local setup and troubleshooting, research documentation and interview materials are available. See [local guide](docs/local-demo.md) and [interview guide](docs/interview.md). |

Across 256 held-out exams from 113 patients, VGG16 detected 74 of 77 annotated opacities and flagged 132 of 179 reference-negative exams. Sensitivity was 96.1%, specificity 26.3%, precision 35.9%, accuracy 47.3%, F1 0.523 and ROC-AUC 0.782. Only sensitivity met its point-estimate target. Its patient-bootstrap 95% interval was 87.8% to 100%. [Independent evaluation and comparison](reports/evaluation/README.md)

All 33 tests passed after phase 16. Keras emitted 24 NumPy deprecation warnings during serialization. The hosted Colab notebook, external validation, sample approval and public deployment remain unverified.
