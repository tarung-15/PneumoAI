"""Small label-preserving perturbations for sealed training rows only."""
import cv2
import numpy as np


def augment_training_image(gray, partition, rng):
    if partition != "train":
        raise ValueError("Augmentation requires a training partition")
    height, width, channels = gray.shape
    if channels != 1:
        raise ValueError("Expected one grayscale channel")
    angle = rng.uniform(-4.0, 4.0)
    affine = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, 1)
    affine[:, 2] += rng.uniform(-0.02, 0.02, 2) * [width, height]
    moved = cv2.warpAffine(gray[..., 0], affine, (width, height),
                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    contrast = rng.uniform(0.95, 1.05)
    return np.clip(moved * contrast, 0, 255).astype(np.float32)[..., None]
