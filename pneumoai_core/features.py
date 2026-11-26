"""The HOG transform shared by forest fitting and evaluation."""
import numpy as np
from skimage.feature import hog


def extract_hog(images):
    images = np.asarray(images)
    if images.ndim != 4 or images.shape[1:] != (224, 224, 1):
        raise ValueError("HOG requires batches of 224x224 grayscale research images")
    return np.stack([
        hog(image[..., 0].astype(np.float64) / 255.,
            orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
        for image in images
    ])
