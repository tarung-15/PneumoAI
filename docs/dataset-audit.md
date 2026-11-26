# Kaggle version 2 audit

The archive downloaded on 2026-11-26 was 2,463,365,435 bytes. Its SHA-256 is f569fe885b0f921e836f3d6bcc8d7b3442f5e0ca4db4533d06b8cf25d2114ea1. The ZIP contains 17,591 entries including OS sidecars and a mirrored directory tree. The auditor found 5,856 extra identical logical paths. Reading every JPEG-bearing directory as independent training data would double-count the cohort.

| Source split | Normal | Pneumonia |
|---|---:|---:|
| Train | 1,341 | 3,875 |
| Validation | 8 | 8 |
| Test | 234 | 390 |

All 5,856 canonical files decoded. Across the cohort, width ranges from 384 to 2,916 pixels (median 1,281) and height from 127 to 2,713 (median 888). There are 32 extra copies by decoded grayscale pixel content after collapsing the repeated directory structure. No exact pixel group crosses an official split or has conflicting labels. Within-test duplicates require explicit handling to avoid counting a repeated image more than once in the primary metrics.

## Acquisition shortcuts

All 283 RGB JPEGs are in the positive class. The 1,583 normal images are all encoded grayscale. The training-set median normal image is 1,640 pixels wide and 1,328 high, compared with 1,168 and 776 in pneumonia. Medians describe each dimension separately. These differences motivate a development-only metadata baseline and paired border/padding tests. Converting both classes to grayscale addresses an obvious channel-count signal; compression patterns, framing and anatomy size can remain.

## Patient identity

There are 170 overlapping train/test pneumonia filename prefixes under the person-number heuristic. Prefixes could be scoped to a folder, represent the same child, or use a different namespace. The mirror has no CSV, text, PDF, JSON or Markdown linkage document. The original ChestXRay2017 ZIP central directory contains 7,397 entries and no document in these formats. The authors' separate code README illustrates OCT categories and provides no X-ray mapping. No confirmed patient overlap or patient independence can be inferred from these filename counts.

## Reproduction

From the repository root in PowerShell:

```powershell
.\scripts\download_data.ps1
.\.venv\Scripts\python research/audit.py data/chest-xray-v2.zip
.\.venv\Scripts\python -m pytest -q tests/test_audit.py
```

If the archive already exists, skip the download. In Colab run `%run research/audit.py data/chest-xray-v2.zip` after making the same ZIP available. Outputs include inventory.csv, pixel_duplicates.csv, review_pairs.csv, audit.json, a class-count chart and a local development-only montage under artifacts/audit/. The first four development examples per class illustrate archive contents; they are not a random population sample. Images remain local pending de-identification review.

Near-copy candidates first pass a 64-bit difference-hash Hamming distance ≤4, then a 48×48 mean-centered normalized intensity similarity ≥0.98 (exact grayscale copies also qualify). These thresholds nominate pairs for review. Cropped, flipped or retouched images can evade either filter. Manually verify candidate pairs before recording duplicate decisions. An unflagged pair provides no patient identity evidence.

External candidate VinDr-PCXR requires a registered user and a signed data-use agreement. Its terms and target labels require separate review before including it. [PhysioNet access conditions](https://physionet.org/content/vindr-pcxr/1.0.0/)

The coarse hash screen yielded 200,483 pairs. The refined screen retained 34 pairs, all verified equal by decoded grayscale pixel hash. The 34 pairwise matches account for 32 extra copies because a group can contain more than two images.
