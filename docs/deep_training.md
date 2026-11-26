# Phases 7 and 8 — convolutional classifiers

The objective is to learn the RSNA lung-opacity label from pediatric frontal X-rays. Normal images and other abnormal images without annotated lung opacity are both negative. A positive prediction describes an image label associated with possible pneumonia. The dataset does not provide a confirmed clinical diagnosis for this task.

## Architecture and mathematics

The custom CNN takes a batch shaped B×224×224×1 with float intensities in [0,255]. Its first layer divides by 255. Four blocks each apply a 3×3 convolution, batch normalization, ReLU and a 2×2 max pool. Padding preserves width and height through each convolution; convolution stride is one and pooling stride is two. The block outputs are B×112×112×16, B×56×56×32, B×28×28×64 and B×14×14×128. Every filter learns a different local pattern. Sliding the same filter across the image shares weights.

A convolution with C input channels and F filters has 3×3×C×F coefficients. This implementation omits the convolution bias because normalization learns an offset. Batch normalization uses training-batch statistics during fitting and accumulated statistics during inference. ReLU takes max(0,x). Max pooling retains the largest response in each local window while reducing spatial resolution.

Global average pooling averages each channel's 14×14 values to produce B×128. A dense ReLU layer produces B×32, dropout randomly masks 40% during fitting and a one-unit dense layer produces B×1 logits. Sigmoid(z)=1/(1+exp(-z)) converts the logit to a score. Saved models return logits so cross-entropy and class-specific Grad-CAM can use them directly.

Binary cross-entropy is -y log(s) -(1-y) log(1-s). The logit derivative is s-y. Backpropagation propagates that error through the head and convolutional layers using the chain rule. Adam uses running gradient moments to adapt the updates. Its initial learning rate is 0.001. Training-class weights n/(2*n_class) increase the loss contribution of less frequent positive examples. Their impact on score calibration must be evaluated later.

The initial custom CNN experiment has a 12-epoch cap, seed 42, batch size 16 and no augmentation. Exact validation average precision selects checkpoints. Four epochs without improvement stops training. A validation-loss plateau lowers the learning rate. This is one development experiment; a small selection set can produce unstable rankings.

VGG16 uses a 224×224×3 float input in [0,255]. Repeat the grayscale channel, reverse RGB to BGR and subtract ImageNet channel means. The serializable VGGPreprocessing layer stores this transformation inside the model. The backbone has five pooling stages, ending in 7×7×512. Global pooling produces 512 features and a one-unit logit head learns the target. Freeze pretrained convolutions for initial head fitting. Unfreeze block 5 and recompile at a lower learning rate for fine-tuning.

## Files and execution

Use the verified Windows environment from docs/environment.md. Model definitions live in pneumoai_core/models.py. The generic training entry point and sealed development loader live in research/deep_training.py. The phase tests are tests/test_deep_models.py.

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python -m pytest -q tests/test_deep_models.py
.\.venv\Scripts\python -m research.deep_training artifacts/rsna-v1 artifacts/cnn-v1 --epochs 12 --batch 16
```

Choose a fresh output directory for every experiment. Existing outputs cause a failure to preserve experiment records. In Colab, from a private checkout and authorized local cohort, use:

```python
!python -m research.deep_training artifacts/rsna-v1 artifacts/cnn-colab-v1 --epochs 12 --batch 16
```

Expected outputs include best.keras, config.json, history.csv, validation_predictions.csv and metrics.json under the run directory. The loader checks the development manifest hashes against the seal and rejects patient overlap. It reads training and validation only. Exact average precision is the step-weighted sklearn measure; it differs from trapezoidal integration of the precision-recall curve.

## Verification and failure review

The tests verify finite input gradients, the saved custom CNN's reload output, VGG channel centering and the freeze/unfreeze contract using synthetic data and random VGG weights. Real runs use pretrained ImageNet weights for VGG. Report actual loss curves, AP and ROC-AUC from the completed run. Warnings about native Windows GPU support mean TensorFlow is using the CPU. Free Colab or Linux GPU environments can accelerate training.

A high training score with weak validation performance suggests overfitting or dataset shift. Compare simpler models, class-specific errors, calibration and repeated seeds using development data. A high-confidence wrong image needs inspection for acquisition markers, framing and other diseases. Attention maps require sanity checks before interpreting them. These checks precede final test evaluation.

## Interview questions

**Why compare a forest with a CNN?** HOG and a forest test whether fixed edge descriptors already capture the useful signal. Any benefit of learned features should be measured against that baseline.

**Why use global average pooling?** It reduces trainable parameters relative to flattening a spatial tensor into a dense classifier. Averaging also discards detailed spatial relationships.

**Why fit the VGG head first?** Its weights start untrained. Training the whole network immediately can disturb pretrained features before the head learns a useful direction.

**Why keep test data sealed?** Model and threshold selection exploit feedback from measured outcomes. Keeping those decisions within development data preserves an independent estimate for the final report.

## Completion gates

Confirm the manifest seal, model serialization, histories and measured validation predictions. Record failures and compute duration. Then compare frozen and fine-tuned transfer learning and conduct a bounded optimization phase. Calibration and final test release follow model selection. Suggested commit: implement and verify convolutional classifiers with reproducible development training.

## CPU-efficient VGG16 experiment

Run the following from the project root in PowerShell:

```powershell
.\.venv\Scripts\python -m research.vgg_transfer artifacts/rsna-v1 artifacts/vgg-v1
```

In Colab use `!python -m research.vgg_transfer artifacts/rsna-v1 artifacts/vgg-colab-v1` after the environment and private cohort checks in notebooks/convolutional_training.ipynb. The notebook itself has not been executed in hosted Colab.

Frozen layers produce the same feature maps for a fixed image. The VGG script computes each development image's block4 output (14×14×512) and global-pooled block5 output (512) once and caches them in memory. The frozen-head model consumes the 512-vector. It trains up to 20 epochs at LR 0.001. The fine-tuning model consumes the 14×14×512 map and updates block5 plus the head for up to four epochs at LR 0.00001. Caching is valid here because lower layers stay frozen and this initial experiment uses no augmentation. Augmenting an input would change those features.

The script exports the whole image model after each stage, selects by validation average precision, reloads the selected export and compares its raw-image predictions to its cached-path predictions. It records both stages and their learning curves. No final threshold is chosen by this script.

The cached no-top ImageNet VGG16 weights matched the official Keras MD5 6d6bbae143d832006294945121d1f1fc before the local experiment.
