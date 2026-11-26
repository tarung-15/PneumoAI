# Phase 5 — inputs for a verified split

Input geometry uses a single 224×224 float grayscale channel, bilinear resizing with aspect ratio preserved, and black padding. The returned box locates the original content for Grad-CAM alignment. Only the VGG adapter repeats channels. Its output is in [0,255]. Keras VGG preprocessing inside the model supplies ImageNet centering. Small rotation, translation and contrast changes are training-only candidate augmentations; evaluate against an unaugmented run.

Supply an authorized de-identified CSV under ignored local data/ with columns key,patient_id,source. The key is the inventory logical path and patient_id is an opaque study pseudonym stable across every source directory and class. Source documents how the mapping was validated. Never include a real hospital identifier. Do not invent these fields by extracting an unverified prefix. The script checks completeness; authenticity requires review of the source.

The audit found 34 review pairs, all exact decoded-pixel matches. Store their confirmed decisions in artifacts/audit/review_decisions.csv. On another archive, independently review nonidentical candidates. Review the evidence source before running:

```powershell
.\.venv\Scripts\python research/split.py artifacts/audit/inventory.csv data/linkage.csv artifacts/audit/review_decisions.csv artifacts/splits
```

The builder links patients and duplicate pairs transitively, removes development groups intersecting the official test set, deduplicates exact development pixels and stratifies remaining groups into train, validation and calibration. It retains official test membership and flags extra identical test rows to omit from primary metrics. A seal records counts and hashes. Missing linkage fails before output. Keep all patient-level files local. No real patient-independent split is available yet.

Verify with `.\.venv\Scripts\python -m pytest -q tests`. The fixtures exercise missing identity, cross-split patient overlap, shape, intensity scale and archive integrity. In Colab run `!python -m pytest -q tests`.
