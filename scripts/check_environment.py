"""Verify the VGG16 preprocessing, gradient and serialization contract on CPU."""
import tempfile
from pathlib import Path

import cv2
import django
import numpy as np
import pandas
import rest_framework
import sklearn
import skimage
import tensorflow as tf
from tensorflow import keras


def main():
    keras.utils.set_random_seed(42)
    pixels = tf.fill((1, 32, 32, 3), 128.0)
    inputs = keras.Input(shape=(32, 32, 3))
    features = keras.applications.VGG16(
        weights=None, include_top=False, input_shape=(32, 32, 3)
    )
    features.trainable = False
    centered = keras.applications.vgg16.preprocess_input(inputs)
    maps = features(centered)
    scores = keras.layers.Dense(1)(keras.layers.GlobalAveragePooling2D()(maps))
    model = keras.Model(inputs, scores)
    model.compile(optimizer="adam", loss=keras.losses.BinaryCrossentropy(from_logits=True))
    loss = model.train_on_batch(pixels, tf.ones((1, 1)))
    assert np.isfinite(loss)
    with tf.GradientTape() as tape:
        tape.watch(pixels)
        score = model(pixels)
    grad = tape.gradient(score, pixels)
    assert grad is not None and np.isfinite(grad.numpy()).all()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "smoke.keras"
        model.save(path)
        restored = keras.models.load_model(path)
        np.testing.assert_allclose(score.numpy(), restored(pixels).numpy(), atol=1e-5)
    print("Smoke test passed using random weights and synthetic pixels.")
    for package in (tf, django, rest_framework, sklearn, skimage, pandas, cv2):
        print(package.__name__, package.__version__)


if __name__ == "__main__":
    main()
