"""Grad-CAM for the deployed VGG architecture and its frozen operating point."""
from dataclasses import dataclass

import numpy as np
import tensorflow as tf
from PIL import Image

from pneumoai_core.calibration import calibrated_scores
from pneumoai_core.preprocessing import SIZE, Geometry, model_input


@dataclass(frozen=True)
class Explanation:
    logit: float
    score: float
    positive: bool
    heatmap: np.ndarray


class VGGGradCAM:
    def __init__(self, model, operating_point):
        backbone = model.get_layer("vgg16")
        self.center = model.get_layer("imagenet_centering")
        self.encoder = tf.keras.Model(
            backbone.input, backbone.get_layer("block5_conv3").output)
        self.head = [backbone.get_layer("block5_pool")] + [
            model.get_layer(name) for name in ("pool", "dropout", "logit")]
        self.calibration = operating_point["calibration"]
        self.threshold = operating_point["threshold"]

    def explain(self, gray):
        pixels = model_input(gray, "vgg16")[None].astype(np.float32)
        features = self.encoder(self.center(pixels), training=False)
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(features)
            x = features
            for layer in self.head:
                x = layer(x, training=False)
            logit = x[0, 0]
        gradient = tape.gradient(logit, features)
        tf.debugging.assert_all_finite(gradient, "Invalid VGG gradients")
        tf.debugging.assert_all_finite(logit, "Invalid VGG output")
        score = float(calibrated_scores(float(logit), self.calibration))
        positive = score >= self.threshold
        weights = tf.reduce_mean(gradient, axis=(1, 2), keepdims=True)
        evidence = tf.reduce_sum(weights * features, axis=-1)[0]
        heat = tf.nn.relu(evidence if positive else -evidence)
        heat = tf.math.divide_no_nan(heat, tf.reduce_max(heat))
        tf.debugging.assert_all_finite(heat, "Invalid Grad-CAM map")
        return Explanation(float(logit), score, positive, heat.numpy())


def align_heatmap(heatmap: np.ndarray, geometry: Geometry):
    """Remove letterbox padding before resizing into oriented source pixels."""
    grid = Image.fromarray(heatmap.astype(np.float32))
    canvas = grid.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    return np.asarray(canvas.crop(geometry.box).resize(
        geometry.original, Image.Resampling.BILINEAR))
