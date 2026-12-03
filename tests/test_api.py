import hashlib
import io
import json
import os

import django
import pytest
from django.core.cache import cache
from PIL import Image

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "backend.settings")
os.environ.setdefault("DJANGO_SECRET_KEY", "test-suite-only")
django.setup()

from backend import service
from rest_framework.test import APIClient


@pytest.fixture
def client(settings, tmp_path):
    settings.SAMPLE_DIR = tmp_path
    settings.ALLOWED_HOSTS = ["testserver"]
    image = io.BytesIO()
    Image.new("L", (96, 64), 80).save(image, format="PNG")
    data = image.getvalue()
    (tmp_path / "fixture.png").write_bytes(data)
    item = {"sample_id": "fixture", "approved": True, "attribution": "Synthetic test",
            "modifications": "Generated", "sha256": hashlib.sha256(data).hexdigest()}
    (tmp_path / "samples.json").write_text(json.dumps([item]))
    cache.clear()
    return APIClient()


def test_public_reads(client):
    assert client.get("/api/metrics/").json()["internal"]["primary"] == service.VERSION
    assert client.get("/api/model-info/").json()["threshold"] == service.point()["threshold"]
    sample, = client.get("/api/samples/").json()["samples"]
    assert sample["preview"].startswith("data:image/png;base64,")
    assert sample["sample_id"] == "fixture"


@pytest.mark.parametrize("body,kind,status", [
    (b'{"sample_id":"unknown"}', "application/json", 404),
    (b'{"sample_id":"fixture","extra":1}', "application/json", 400),
    (b'{"sample_id":"../private"}', "application/json", 400),
    (b'not json', "application/json", 400),
    (b'x' * 2049, "application/json", 413),
    (b'image', "multipart/form-data", 415),
])
def test_rejected_requests(client, body, kind, status):
    assert client.generic("POST", "/api/predict/", body, content_type=kind).status_code == status


def test_busy_and_throttled(client):
    with service.inference_lock:
        assert client.post("/api/predict/", {"sample_id": "fixture"}, format="json").status_code == 503
    for _ in range(9):
        assert client.post("/api/predict/", {}, format="json").status_code == 400
    assert client.post("/api/predict/", {}, format="json").status_code == 429


def test_integrity_failures(client, settings):
    (settings.SAMPLE_DIR / "fixture.png").write_bytes(b"invalid")
    assert client.get("/api/samples/").status_code == 503
    settings.MODEL_BUNDLE_DIR = settings.SAMPLE_DIR
    service._load.cache_clear()
    assert client.get("/api/health/").status_code == 503
    (settings.MODEL_BUNDLE_DIR / "best.keras").write_bytes(b"wrong artifact")
    assert client.get("/api/health/").status_code == 503


def test_model_response_contract(client, monkeypatch):
    import numpy as np
    from pneumoai_core.gradcam import Explanation

    class Engine:
        def explain(self, gray):
            assert gray.shape == (224, 224, 1)
            return Explanation(1., .7, True, np.ones((14, 14), dtype=np.float32))

    monkeypatch.setattr(service, "engine", Engine)
    assert client.get("/api/health/").json()["approved_samples"] == 1
    result = client.post("/api/predict/", {"sample_id": "fixture"}, format="json").json()
    assert result["model_version"] == service.VERSION and result["score"] == .7
    for key in ("original", "heatmap", "overlay"):
        assert result[key].startswith("data:image/png;base64,")
