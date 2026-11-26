# Development comparison

These are actual validation results from the first local experiments on pediatric RSNA opacity classification. The comparison uses 125 images from 59 patients. Image-level average precision and ROC-AUC measure ranking across possible score thresholds. Average precision uses sklearn's step-weighted definition. The validation set was used for hyperparameter and checkpoint selection. It is unsuitable for an unbiased final performance claim.

| Model | Average precision | ROC-AUC |
|---|---:|---:|
| HOG + Random Forest | 0.696272 | 0.833845 |
| Custom CNN | 0.491698 | 0.735565 |
| Frozen VGG16 | 0.687963 | 0.798833 |
| Fine-tuned VGG16 | 0.707518 | 0.801290 |

Fine-tuning improved VGG16's validation AP from 0.687963 to 0.707518. The forest retains the highest ROC-AUC. Differences require repeated seeds, uncertainty estimates, calibration, operating-point analysis and computational measurements before final selection. All runs used seed 42. The initial deep-learning comparison used no augmentation.

The CNN has 102,033 parameters. Its validation BCE is 0.541308 after 12 epochs, with 444.79 seconds of fitting and checkpoint export. Its training accuracy and loss histories are under artifacts/cnn-v1 locally. The CNN continued improving near its budget limit, so longer bounded development training merits investigation. Class weighting makes training loss different from the unweighted validation loss.

VGG16 has 14,715,201 parameters. Its frozen and fine-tuned validation BCE values are 0.573805 and 0.542658. A 20-epoch frozen head and four-epoch fine-tuning stage took 525.51 seconds in total on the Windows CPU environment. Caching frozen-layer features accounted for 233.50 seconds of that time. The selected full image export is 58,950,413 bytes and its SHA-256 is 8b8224d486da114ef3ebc1d6703e2b2690ac7d338de7fe55698da7bd46a60f6e. Reloaded raw-image scores match the cached training branch within the checked numerical tolerance.

[Comparison chart](model_comparison.png) · [Machine-readable table](model_comparison.csv) · [Training methodology and commands](../../docs/deep_training.md)

Reproduce the aggregate chart in PowerShell from the project root:
```powershell
.\.venv\Scripts\python -m research.compare_development artifacts reports/development
```

Local run directories and image-level predictions remain private. The final test set, operating threshold, calibration and external validation remain pending. The dataset target is an opacity annotation associated with possible pneumonia. No medical diagnostic claim follows from these experiments.

## Training population

The 767 training images include 232 positive opacities, 273 normal radiographs and 262 other abnormal radiographs without annotated opacity. Ages 1–5 contribute 48 images; ages 6–11 contribute 296; ages 12–17 contribute 423. AP and PA views contribute 429 and 338 images respectively. The small younger-child sample is a limitation. These descriptive counts concern training only.

[Training distribution](training_distribution.png) · [Aggregate demographics](training_demographics.json)

## Completed optimization

A bounded VGG head grid tested learning rates 0.001/0.0003 and dropout 0.2/0.4 at seeds 42 and 73. The chosen head configuration was LR 0.001 with dropout 0.4. Its mean AP was 0.644942. Adding one mild training-only augmented view per image reduced mean AP to 0.622334, and augmentation remained unselected. The final single-seed block5 fine-tuning reached AP 0.710850 and ROC-AUC 0.813882. This is a small improvement over the initial VGG run.

The continued CNN reached AP 0.605911 and ROC-AUC 0.811425 after the declared eight additional epochs. The original forest remains at AP 0.696272 and ROC-AUC 0.833845. The frozen primary development choice is vgg-search-v1. Model selection used validation AP, with differences within 0.005 treated as engineering ties resolved by lower uncalibrated BCE and then saved artifact size.

[Search chart](optimization.png) · [All ten head trials](optimization_trials.csv) · [Aggregate search results](optimization_result.json) · [Frozen choices and hashes](selection.json) · [Methods](../../docs/optimization.md)

Repeated seeds cover the head search. Fine-tuning seed variability, external generalization and calibration remain additional limitations. Private augmentation montages were inspected for gross geometry and laterality on four paired training images. A radiologist augmentation review has not been performed. The comparison concerns these pipelines under their stated budgets.
