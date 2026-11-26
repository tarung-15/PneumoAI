"""Shared aspect-preserving input geometry for reviewed research radiographs."""
from io import BytesIO
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

SIZE = 224


@dataclass(frozen=True)
class Geometry:
    original: tuple[int, int]
    box: tuple[int, int, int, int]


def prepare(data: bytes):
    if not 0 < len(data) <= 10 * 1024 * 1024:
        raise ValueError("Unsupported encoded image size")
    with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as image:
        if image.width * image.height > 16_000_000 or getattr(image, "n_frames", 1) != 1:
            raise ValueError("Unsupported image dimensions or frame count")
        if image.mode not in {"L", "RGB"}:
            raise ValueError("Expected an 8-bit grayscale or RGB research image")
        grayscale = ImageOps.exif_transpose(image).convert("L")
        width, height = grayscale.size
        ratio = SIZE / max(width, height)
        size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
        resized = grayscale.resize(size, Image.Resampling.BILINEAR)
        canvas = Image.new("L", (SIZE, SIZE))
        x, y = (SIZE - size[0]) // 2, (SIZE - size[1]) // 2
        canvas.paste(resized, (x, y))
        geometry = Geometry((width, height), (x, y, x + size[0], y + size[1]))
        return np.asarray(canvas, dtype=np.float32)[..., None], geometry


def model_input(gray, family):
    if gray.shape != (SIZE, SIZE, 1):
        raise ValueError("Expected a single preprocessed grayscale image")
    if family == "vgg16":
        # VGG's RGB-to-BGR and mean subtraction belong inside the saved model.
        return np.repeat(gray, 3, axis=-1)
    if family == "cnn":
        # The scratch model owns its 1/255 scaling layer.
        return gray
    if family == "forest":
        return gray[..., 0] / 255.0
    raise ValueError("Unknown model family")
