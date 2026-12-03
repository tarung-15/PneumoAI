# PneumoAI

An educational research project comparing classifiers on pediatric frontal RSNA chest radiographs. The target is annotated lung opacity compatible with possible pneumonia. Normal and other abnormal exams without annotated opacity form the negative class. The API accepts curated sample identifiers only. A model score describes the model output. It cannot diagnose disease, recommend treatment or support decisions about an individual.

Start with [the project plan](PROJECT_PLAN.md), [architecture and verification contract](ARCHITECTURE.md), [dataset card](DATASET_CARD.md), [experiment protocol](EXPERIMENTS.md), [model card](MODEL_CARD.md) and [current status](PROJECT_STATUS.md). Local training and independent internal evaluation are complete. The public application is pending.

## Working locally

On the prepared Windows workstation, start Docker Desktop and run the local demonstration from the repository root.

~~~powershell
.\scripts\start-local.ps1
~~~

Open [the local sample gallery](http://127.0.0.1:8080/#gallery) to try four private validation examples. [Local walkthrough](docs/local-demo.md) ? [Interview guide](docs/interview.md)

See [environment setup](docs/environment.md) for the Python 3.11, React and Linux CPU workflows. The transfer-learning candidate is ImageNet VGG16 with a pooled binary classification head. Follow the milestone evidence in PROJECT_STATUS.md.

## Implemented milestones

[Environment setup](docs/environment.md) � [Worked CNN and gradient example](docs/fundamentals.md) � [Measured dataset audit](docs/dataset-audit.md) � [Colab audit notebook](notebooks/dataset_audit.ipynb) � [Preprocessing and split requirements](docs/partitioning.md). 

## Measured development experiments

The custom CNN and VGG16 have completed initial training. [Actual comparison results](reports/development/README.md) include the Random Forest baseline and limitations. [Training guide](docs/deep_training.md) explains tensor dimensions, mathematics and run commands.

Across 256 held-out exams from 113 patients, VGG16 detected 74 of 77 annotated opacities and flagged 132 of 179 reference-negative exams. Sensitivity was 96.1%, specificity 26.3%, precision 35.9%, accuracy 47.3%, F1 0.523 and ROC-AUC 0.782. Only sensitivity met its point-estimate target. Its patient-bootstrap 95% interval was 87.8% to 100%. [Independent evaluation and comparison](reports/evaluation/README.md)

## Phase 11 explanations

Private validation examples now pair the original X-ray with class-specific Grad-CAM and an overlay. [Grad-CAM guide](docs/gradcam.md)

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
