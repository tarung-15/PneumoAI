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
