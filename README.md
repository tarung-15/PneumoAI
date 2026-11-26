# PneumoAI

An educational research project comparing classifiers on pediatric frontal RSNA chest radiographs. The target is annotated lung opacity compatible with possible pneumonia. Normal and other abnormal exams without annotated opacity form the negative class. The proposed public service accepts curated sample identifiers only. A model score describes the model output. It cannot diagnose disease, recommend treatment or support decisions about an individual.

Start with [the project plan](PROJECT_PLAN.md), [architecture and verification contract](ARCHITECTURE.md), [dataset card](DATASET_CARD.md), [experiment protocol](EXPERIMENTS.md), [model card](MODEL_CARD.md) and [current status](PROJECT_STATUS.md). Local baseline training has begun. Public model artifacts and the application await independent evaluation.

## Working locally

See [environment setup](docs/environment.md) for the Python 3.11, React and Linux CPU workflows. The transfer-learning candidate is ImageNet VGG16 with a pooled binary classification head. Follow the milestone evidence in PROJECT_STATUS.md.

## Implemented milestones

[Environment setup](docs/environment.md) � [Worked CNN and gradient example](docs/fundamentals.md) � [Measured dataset audit](docs/dataset-audit.md) � [Colab audit notebook](notebooks/dataset_audit.ipynb) � [Preprocessing and split requirements](docs/partitioning.md). Patient-linked research training and public app deployment are pending.

## Measured development experiments

The custom CNN and VGG16 have completed initial training. [Actual comparison results](reports/development/README.md) include the Random Forest baseline and limitations. [Training guide](docs/deep_training.md) explains tensor dimensions, mathematics and run commands. The test set and final operating point remain reserved.
