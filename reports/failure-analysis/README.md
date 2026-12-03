# Phase 12 frozen VGG16 failure analysis

All 125 validation exams from 59 patients were included. The review reused the frozen calibration and operating threshold. Each unmodified score matched its saved validation prediction to numerical tolerance. All comparisons below are descriptive.

## Paired image perturbations

Replace each exam's outer eight pixels on all sides with its median intensity. Independently apply the same fill to a central 72 by 96 rectangle. Both masks cover 6,912 pixels. Each comparison uses the same original image as its reference.

| Mask | Decisions changed | Positive to negative | Negative to positive | Median absolute score change | Flip rate (patient-bootstrap 95% interval) |
|---|---:|---:|---:|---:|---:|
| border | 10/125 | 1 | 9 | 0.047 | 8.0% (3.4% to 14.0%) |
| center | 30/125 | 0 | 30 | 0.226 | 24.0% (15.2% to 33.6%) |

A flip is a score crossing the frozen threshold. Border masking may remove anatomy and both masks introduce artificial edges. The center control measures sensitivity to a second location. A causal marker or scanner shortcut requires evidence from acquisition-matched images and an independent site.

## Unmodified validation errors

| Group | Exams | Patients | TP | FP | TN | FN | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AP | 60 | 23 | 29 | 30 | 0 | 1 | 96.7% | 0.0% |
| PA | 65 | 45 | 5 | 31 | 27 | 2 | 71.4% | 46.6% |
| 0-5 | 13 | 11 | 3 | 9 | 1 | 0 | 100.0% | 10.0% |
| 12-17 | 79 | 37 | 18 | 39 | 20 | 2 | 90.0% | 33.9% |
| 6-11 | 33 | 13 | 13 | 13 | 6 | 1 | 92.9% | 31.6% |
| Lung Opacity | 37 | 12 | 34 | 0 | 0 | 3 | 91.9% | undefined |
| No Lung Opacity / Not Normal | 34 | 22 | 0 | 26 | 8 | 0 | undefined | 23.5% |
| Normal | 54 | 39 | 0 | 35 | 19 | 0 | undefined | 35.2% |

A patient may contribute to several subgroups. Differences can reflect patient mix, view, label prevalence and repeated exams. Small denominators make rates unstable. Verify apparent gaps on independent, patient-linked cohorts before changing a model.

## Unsupported inputs

- Black input received opacity score 0.5635 and crossed the threshold: True.
- Gray input received opacity score 0.5427 and crossed the threshold: True.
- Noise input received opacity score 0.8405 and crossed the threshold: True.

A numeric output gives no assurance that the input is a radiograph. The public API must restrict predictions to a server-side approved sample catalog. Verify rejection of unknown identifiers, raw uploads and remote image URLs during API integration.

## Reproduce and review

From the repository root, use the locked research environment and the existing RSNA archive, frozen checkpoint and validation artifacts.

~~~powershell
.\.venv\Scripts\python -m research.failure_analysis
~~~

On Colab with those same artifacts mounted, run `!python -m research.failure_analysis`. Only aggregate results belong in the public report. A checkpoint digest or score-parity failure requires restoring the matching artifacts before interpreting the results.

Review the [four selected validation errors and controls](../../docs/gradcam.md), [independent test metrics](../evaluation/README.md) and [engineering risk register](../../ARCHITECTURE.md). Clinical verification, external validation and deployed-service safeguards remain open.
