"""Read only pinned model artifacts and curator-selected image bytes."""
import base64
import hashlib
import io
import json
import re
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
from django.conf import settings
from PIL import Image, ImageOps

from pneumoai_core.preprocessing import prepare

VERSION = "vgg-search-v1"
NOTICE = "Educational research on pediatric RSNA lung-opacity annotations. Clinical diagnosis and treatment decisions are outside this model's intended use."
SAFE_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,47}")
REPORT = Path(__file__).resolve().parents[1] / "reports/evaluation"
inference_lock = Lock()
load_lock = Lock()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def evaluation():
    return read_json(REPORT / "results.json")


@lru_cache(maxsize=1)
def point():
    data = (REPORT / "operating_points.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != evaluation()["operating_points_sha256"]:
        raise ValueError("Operating point mismatch")
    return json.loads(data)[VERSION]


@lru_cache(maxsize=1)
def _load():
    from tensorflow import keras
    from pneumoai_core import models  # Register saved preprocessing.
    from pneumoai_core.gradcam import VGGGradCAM

    path = settings.MODEL_BUNDLE_DIR / "best.keras"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != point()["artifact_sha256"]:
            raise ValueError("Model digest mismatch")
    return VGGGradCAM(keras.models.load_model(path, compile=False), point())


def engine():
    with load_lock:
        return _load()


def catalog():
    entries = read_json(settings.SAMPLE_DIR / "samples.json")
    if not isinstance(entries, list):
        raise ValueError("Catalog must be a list")
    result = {}
    for item in entries:
        key = item["sample_id"]
        if (item["approved"] is not True or not SAFE_ID.fullmatch(key)
                or key in result or not re.fullmatch(r"[a-f0-9]{64}", item["sha256"])
                or not all(isinstance(item[k], str) and item[k].strip()
                           for k in ("attribution", "modifications"))):
            raise ValueError("Invalid sample catalog")
        result[key] = item
    return result


def sample_image(item):
    path = settings.SAMPLE_DIR / (item["sample_id"] + ".png")
    with path.open("rb") as stream:
        data = stream.read(10 * 1024**2 + 1)
    if hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ValueError("Sample digest mismatch")
    gray, geometry = prepare(data)
    with Image.open(io.BytesIO(data)) as image:
        # Reconstruct from pixels to discard private metadata in responses.
        original = Image.fromarray(np.asarray(ImageOps.exif_transpose(image).convert("L")))
    return original, gray, geometry


def png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def predict(item):
    from pneumoai_core.gradcam import align_heatmap

    original, gray, geometry = sample_image(item)
    model = engine()
    start = perf_counter()
    result = model.explain(gray)
    elapsed = (perf_counter() - start) * 1000
    heat = align_heatmap(result.heatmap, geometry)
    base = np.asarray(original.convert("RGB"), dtype=np.float32)
    color = np.array([255., 85., 0.], np.float32)
    alpha = heat[..., None] * 0.65
    overlay = Image.fromarray(np.uint8(base * (1-alpha) + color * alpha))
    return {"sample_id": item["sample_id"], "model_version": VERSION,
            "class": "opacity" if result.positive else "no_annotated_opacity",
            "score": result.score, "threshold": point()["threshold"],
            "status": "research_only", "uncertainty": "Individual prediction reliability is unknown.",
            "inference_ms": round(elapsed, 2), "original": png(original),
            "heatmap": png(Image.fromarray(np.uint8(heat * 255))), "overlay": png(overlay),
            "explanation_status": "available" if heat.any() else "no_positive_evidence",
            "notice": NOTICE}
