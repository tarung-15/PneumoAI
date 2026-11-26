# Project status — 2026-11-26

| Phase | Evidence |
|---|---|
|1 — Requirements|Design and release gates verified. VGG16 is the transfer model requested by the owner. HOG/Random Forest and scratch CNN remain comparators.|
|2 — Environment and GitHub|Public repository at https://github.com/tarung-15/PneumoAI. Windows Python 3.11 and Linux Docker synthetic VGG16 train/gradient/reload tests passed. TensorFlow 2.21.0, Keras 3.15.1, Django 5.2.19, DRF 3.18.3. Separate transitive locks. React 19.3.1, Bootstrap 5.3.9, Vite 7.3.8 installed.|
|3 — Fundamentals|Executed hand-derived convolution and backpropagation. Scalar example gradient −2.5 and BCE 0.693147 → 0.251929.|
|4 — Dataset and EDA|Verified archive checksum, source counts, decode outcomes, repeated roots, exact duplicates, review candidates, dimensions and acquisition shortcuts. Wrote local figures. See docs/dataset-audit.md.|
|5 — Preprocessing and splits|Real development samples from both classes transformed successfully. Seeded augmentation checked on synthetic data. Three pytest tests passed. Synthetic patient linkage produced group-disjoint manifests. Real split blocked pending verified, de-identified patient linkage or an approved alternative cohort.|
|6–20|Pending. No pneumonia-trained weights, clinical performance, validated operating threshold or live application.|

Colab audit notebook added. Its underlying audit ran on Windows; the notebook has not been executed in hosted Colab. Linux smoke testing used a dependency-resolved image; the Dockerfile now pins its base and frozen environment for subsequent builds. No public samples have been approved.

PediCXR v1.0.0 selected as the replacement primary cohort. Published one-study-per-patient provenance and radiologist labels verified. Phase 4 must be repeated for this cohort. Restricted data access and a real release preflight are pending. The Kaggle audit remains historical.

Private DICOM release audit implemented. Five Windows tests passed, including synthetic duplicate pixels and an unreadable DICOM. No PediCXR files found in the project or a matching entry in Downloads. Real-cohort verification and training pending.

Supplied RSNA Stage 2 archive audited. Patient linkage and pediatric counts verified. Selection as a primary opacity cohort would change the prediction target. No model was fitted.

RSNA cohort v1 sealed with seed 42. Train 767 images/335 patients; validation 125/59; calibration 128/54; test 256/113. All 1276 pediatric DICOMs decoded with expected 8-bit MONOCHROME2 encoding. No exact copies or candidate pairs at normalized similarity 0.98. Negative class includes normal and other abnormal exams. Baseline development run in progress.

Random Forest initial baseline completed. Best validation AP 0.696272 and ROC-AUC 0.833845. Five existing tests passed. VGG16 pneumonia-related training remains pending.

Phase 7 custom CNN verified. Synthetic model tests passed and the real 12-epoch development run completed. Validation AP 0.491698, ROC-AUC 0.735565. Learning curves saved. Phase 8 VGG16 is next.
