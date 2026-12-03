# Explaining the frozen pediatric opacity classifier

A reviewer can open a local comparison panel to see the original radiograph, a class-specific heatmap and a registered overlay. The displayed score always refers to the opacity class. The heatmap explains the class selected by the frozen threshold. This distinction matters for a negative prediction.

## From a prediction to a heatmap

The shared image transform produces a 224 by 224 grayscale tensor. VGG16 receives three copies of that channel and applies its saved ImageNet preprocessing. The final convolution produces 512 feature maps with 14 by 14 spatial locations each. Its existing pooling and classification layers convert those activations into the scalar logit z.

Let t equal z for a positive decision and -z for a negative one. For each channel k, average the gradient of t over its 196 locations to obtain a weight. At each location sum its 512 activations multiplied by their respective weights. ReLU retains evidence pointing toward the explained class. Divide by the largest positive value for display. An all-zero map means no positive evidence survived this calculation. Intensities are relative within each image. The underlying method is described by [Selvaraju et al.](https://arxiv.org/abs/1610.02391).

Why use a logit? A sigmoid near saturation can make gradients tiny. The frozen calibrator increases monotonically with z, so the logit preserves the score direction. Use the calibrated score and saved threshold when assigning the predicted class.

## Run the private review

From the repository root in the existing Windows research environment, run

~~~powershell
.\.venv\Scripts\python -m research.gradcam_review
.\.venv\Scripts\python -m pytest -q tests
~~~

On Colab, after installing the project's Linux dependencies and mounting the same research artifacts at the documented relative paths, run

~~~python
!python -m research.gradcam_review
~~~

The review requires the frozen checkpoint, its saved validation scores, the prepared cohort and the RSNA ZIP. A digest mismatch means the checkpoint or source differs from the recorded run. Restore the matching artifact before interpreting the panels. See [the environment guide](environment.md).

The script selects the most extreme validation decision in each available confusion-matrix cell. These are deliberately selected examples. Use the independent evaluation report to estimate error rates. Local panels are saved under artifacts/gradcam-validation. They require separate review before any public use.

## Verification and interpretation

The review compares the recovered source pixels with their digest, the model input with the saved cohort tensor, the explanation logit with ordinary inference, and the resulting raw score with the original validation prediction. The tests exercise signed class evidence, zero gradients and padding removal for rectangular images.

Why can a false alarm have a bright heatmap? Normalization gives even a weak nonzero activation a peak of one. An edge or acquisition marker can influence the score, and the 14 by 14 grid has limited spatial detail. The heatmap cannot establish medical correctness or prove the location of pneumonia. Occlusion experiments can probe whether changing a specific region changes the score. They require extra inference and can introduce artificial image changes.
