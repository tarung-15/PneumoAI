# Changelog

## 2026-11-26

Established Phase 1 research and engineering requirements, preliminary data and model cards, a split and evaluation protocol, a risk register and release gates.

Adopted VGG16 preprocessing and fine-tuning, initialized the repository and added a synthetic environment check.

Verified Windows and Linux VGG16 runtime checks. Added an executed fundamentals lesson, measured dataset audit, Colab audit notebook, shared preprocessing and a tested group-aware partition builder. Documented unresolved patient linkage.

Selected PediCXR as the replacement cohort and added a test-outcome-blind inventory check.

Added aggregate private DICOM decoding and cross-partition pixel checks.

Added the executed RSNA pediatric cohort and NIH linkage audit.

Implemented and trained the custom CNN, verified gradients and serialization, and recorded its actual validation results.

Completed VGG16 feature extraction and block5 fine-tuning, verified cached-path and whole-model parity, and published the measured development comparison. Eight tests passed.

Completed the bounded VGG search, augmentation comparison and CNN continuation. Froze the primary and benchmark models before calibration. Added training population charts and documented younger-child underrepresentation.

## Phase 10 evaluation

Verified the frozen internal evaluation and published aggregate comparison tables and plots. [Independent evaluation and comparison](reports/evaluation/README.md)

## Phase 11 explanations

Added VGG16 Grad-CAM, verification tests and a private validation-panel generator. [Grad-CAM guide](docs/gradcam.md)

## Phase 12 failure analysis

Border masking changed 10 of 125 validation decisions and equal-area center masking changed 30. VGG16 flagged all 30 reference-negative AP exams and 31 of 58 reference-negative PA exams. Blank and noise images also exceeded the threshold. The public prototype requires approved sample IDs. [Failure analysis](reports/failure-analysis/README.md)

## Phase 13 backend

The five Django REST endpoints passed a loopback HTTP check with the frozen VGG16 checkpoint and a temporary private validation sample. The returned calibrated score matched the saved prediction and all three PNG panels decoded. The public catalog has zero approved samples. [API setup and verification](docs/api.md)

## React workspace and local integration

The eight-view React workspace builds with Vite and Bootstrap. A headless Edge check exercised desktop navigation and a 390-pixel mobile layout, the empty catalog, and gallery-to-prediction navigation with a temporary private fixture. The real Django/VGG16 response matched the displayed saved validation score to four decimal places. Original, heatmap and overlay rendered at 224 by 224. [Workspace guide](docs/frontend.md)

## Phase 16 release checks

All 33 tests passed. The release checks cover sample approval, metadata removal, error-log privacy, recovery, CORS and simulated HTTPS. PyPI returned no active advisories for 65 distinct pins across the two Python locks. npm audit and pip check passed. [Release verification](docs/release-verification.md)

## Local container release

Both Docker images built. The Linux backend passed all 33 tests. The loopback Compose stack served all five endpoints and four private validation predictions with decodable 224 by 224 PNG panels. Observed model and Grad-CAM times were 516 to 716 ms for those four requests. This is a functional check on the local CPU. [Local demo guide](docs/local-demo.md)
