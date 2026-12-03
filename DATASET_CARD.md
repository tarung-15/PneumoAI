# Dataset card — feasibility

Kaggle metadata retrieved 2026-11-26: paultimothymooney/chest-xray-pneumonia v2, totalBytes 1236482806, licenseName “Other (specified in description)”. The description explicitly specifies CC BY 4.0 and credits the original release. Upstream Mendeley Data v2, Daniel Kermany, Kang Zhang and Michael Goldbaum, DOI 10.17632/rscbjbr9sj.2, lists CC BY 4.0. Preserve authors, title, version, source, license link and changes for each released sample. Review the precise archive and accompanying notices before redistribution. [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), [metadata](https://api.kaggle.com/v1/datasets/view/paultimothymooney/chest-xray-pneumonia), [original](https://data.mendeley.com/datasets/rscbjbr9sj/2), [licence](https://creativecommons.org/licenses/by/4.0/).

Single-center Guangzhou routine-care AP radiographs from children aged 1–5, with source quality filtering and physician grading. JPEG folders train/val/test contain NORMAL/PNEUMONIA. Bacterial and viral examples share one positive class. Adult, neonatal, lateral-view, portable-device, low-quality and other-hospital generalization require distinct evidence. Spectrum restriction and prevalence change can alter both error rates and score interpretation.

The mirror describes 5,863 images. Published analyses report 5,856 (4,273 pneumonia and 1,583 normal, about 73% positive), including 624 internal test images. A reported mirror validation set has just 16 images. These are literature figures, not measured archive counts. Reconcile by archive version, root, split, label, decoder success, metadata and copies. Never silently drop files to match a published total. [Population and counts](https://pmc.ncbi.nlm.nih.gov/articles/PMC11410760/), [reported split](https://pmc.ncbi.nlm.nih.gov/articles/PMC8506182/).

## Audit procedure

1. Download one version, record archive SHA-256, provenance, extraction rules and inventory before transforms. Exclude OS sidecars and duplicate directory trees by explicit rule. Read bytes with bounded size and pixels, verify and reopen for full decoding. Count exceptions by category.
2. Record dimensions, aspect ratios, channels, bit depth and file-size quantiles per split/class. Compare class distributions and plot stratified development examples. Audit labels and burned-in identifiers privately before approving any demonstration image.
3. Hash original bytes and canonical decoded pixel arrays. Find likely near copies with perceptual hashes and verify visually. Connect images by validated patient identity or confirmed duplicate edges, quarantine conflicting labels and ambiguous identities. A negative duplicate scan cannot establish patient independence. The upstream filename description specifically concerns OCT. Obtain chest-specific documentation or a validated linkage table before asserting patient disjointness.
4. Preserve official test membership. Remove matching development groups when contamination crosses its boundary, document exclusions and counts. If sufficient linkage cannot be established, block the patient-independent claim and gate dependent experiments, or obtain a suitably documented dataset. Repartition eligible development groups by stratified group assignment before augmentation. Keep test labels and pixels out of exploratory model work except predeclared integrity checks.
5. Investigate VinDr-PCXR as an independent pediatric cohort. Check permitted access, label definitions, view, ages, patient identifiers, negatives and ambiguity. Freeze mapping before scoring. Air-space opacity alone is insufficient as a pneumonia diagnosis, and absence of an annotation need not establish a normal radiograph. Document unusable records or incompatible outcomes. Published external performance drops motivate separate reporting. [VinDr-PCXR](https://physionet.org/content/vindr-pcxr/1.0.0/), [external generalization study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8515154/).

No archive decoded, cases approved or partition certified in Phase 1.

## Measured archive update

See [the executed audit](docs/dataset-audit.md) for the 5,856 decoded files, distributions, duplicate accounting and identity evidence. The earlier feasibility figures above describe the planning baseline.

## Replacement primary cohort selected on 2026-11-26

PediCXR (VinDr-PCXR v1.0.0) comprises 9,125 pediatric studies from Vietnam. The authors document one radiograph per distinct patient, with 7,728 official training studies and 1,397 official test studies. Use the anonymous study identifier as the grouping key specifically for this release. A new population requires new prevalence, view, age and label audits. Keep the test partition sealed. The proposed binary comparison uses explicit pneumonia-related global diagnoses (including bronchopneumonia) versus explicit No finding. Confirm exact spellings, reader rules, co-labels and ambiguous exclusions from training metadata before freezing the mapping. Other diseases and missing labels cannot automatically supply negative cases. This comparison estimates performance against normal controls only.

Files are restricted to registered users signing the PhysioNet agreement. Keep source DICOMs, annotations and derived previews within an authorized private environment. Each person accessing the records needs their own authorized access. Use separately reviewed and licensed public samples for the eventual demo and review model release terms before publication. The NIH pediatric subset is a possible external comparison with report-derived labels and different reference quality.

With authorized files in the private environment, run the following from the project root:
```powershell
.\.venv\Scripts\python research/pedicxr_preflight.py data/pedicxr
```
The check compares DICOM filename identifiers against the annotation identifiers in both splits, rejects overlaps and verifies release counts. It reads only the image_id column and does not decode files or validate diagnoses. Next validate DICOM photometric interpretation, intensity windowing and duplicate content before splitting development cases. Synthetic tests have run. Restricted records have not been accessed.

[PhysioNet release and access agreement](https://physionet.org/content/vindr-pcxr/1.0.0/) · [Authors' data descriptor](https://www.nature.com/articles/s41597-023-02102-5) · [NIH pediatric external study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8515154/)

### Private DICOM audit

In the authorized environment, from the repository root on Windows:

```powershell
.\.venv\Scripts\python -m research.pedicxr_audit data/pedicxr
```

Pass the directory containing train/ and test/ if your download has another root. This first verifies release membership, then decodes the pixel array of every study and prints aggregate dimensions, photometric modes, transfer syntaxes, decoder failure counts and exact-pixel duplication by split. It exits unsuccessfully on any decoding failure or exact cross-split pixel match. Missing compression codecs can cause decoding failures; check the transfer syntax privately before adding the corresponding decoder. Pixel hashes compare stored intensities; this check alone does not detect near copies. The command emits no patient identifiers, images or test labels.

## RSNA Stage 2 feasibility audit

The user-supplied ZIP has 26,684 labeled training exams and 3,000 challenge test images. Reading only training DICOM headers, collapsing repeated annotation rows per exam and joining the official RSNA-to-NIH mapping yielded 1,276 under-18 exams from 561 unique NIH patients. Counts were 385 lung opacity (140 patients), 462 normal (354), and 429 other abnormal without lung opacity (222). Patients may appear in multiple classes. Group by original NIH patient prefix across all included exams. The challenge UUID alone identifies an exam. The positive target is a radiographic opacity judged compatible with possible pneumonia. An experiment using this cohort must name that target explicitly. The 3,000 challenge test images have no reference labels in this ZIP; any scored holdout must be reserved by patient from the labeled pool before tuning. Challenge test pixels were untouched.

Reproduce from the repository root after saving the official mapping locally:
```powershell
.\.venv\Scripts\python -m research.rsna_feasibility data/rsna-pneumonia-detection-challenge.zip data/rsna-nih-mapping.json
```
[RSNA archive, terms and mapping](https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pneumonia-detection-challenge-2018) · [Annotation protocol](https://pubs.rsna.org/doi/10.1148/ryai.2019180041)

### Active training population coverage

Training-only metadata inspection found 767 images comprising 273 Normal, 262 No Lung Opacity / Not Normal and 232 Lung Opacity. Ages 1–5 contribute 48 images, ages 6–11 contribute 296 and ages 12–17 contribute 423. Acquisition view is AP for 429 and PA for 338. These are image counts and correlated serial examinations can contribute more than once per child. No reserved partition was read by this demographic inspection. Limited younger-child coverage constrains generalization claims.

[Training distribution](reports/development/training_distribution.png) · [Aggregate metadata](reports/development/training_demographics.json)

## Phase 10 evaluation

The reserved RSNA test partition was used for the frozen evaluation. It contains 77 annotated opacity exams and 179 reference-negative exams among 113 patients. This cohort is now an evaluated holdout. [Independent evaluation and comparison](reports/evaluation/README.md)
