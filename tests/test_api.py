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

def test_catalog_approval_and_anonymous_cors(client, settings):
    settings.CORS_ALLOWED_ORIGINS = ["https://workspace.example"]
    for origin, allowed in [("https://workspace.example", True), ("https://other.example", False)]:
        response = client.get("/api/model-info/", HTTP_ORIGIN=origin)
        assert (response.get("access-control-allow-origin") == origin) == allowed
        assert "access-control-allow-credentials" not in response
        assert not response.cookies
        assert response["X-Content-Type-Options"] == "nosniff"
    assert client.get("/api/model-info/", HTTP_HOST="unknown.example").status_code == 400
    path = settings.SAMPLE_DIR / "samples.json"
    entry, = json.loads(path.read_text())
    entry["approved"] = False
    path.write_text(json.dumps([entry]))
    assert client.get("/api/samples/").status_code == 503
    assert client.post("/api/predict/", {"sample_id": "fixture"}, format="json").status_code == 503


def test_metadata_removed_from_preview_and_original(client, settings):
    import base64
    from PIL.PngImagePlugin import PngInfo

    path = settings.SAMPLE_DIR / "fixture.png"
    marker = "synthetic-metadata-canary"
    tags = PngInfo()
    tags.add_text("Comment", marker)
    Image.new("L", (12, 10), 80).save(path, pnginfo=tags)
    assert marker.encode() in path.read_bytes()
    manifest = settings.SAMPLE_DIR / "samples.json"
    entry, = json.loads(manifest.read_text())
    entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps([entry]))
    sample, = client.get("/api/samples/").json()["samples"]
    original, _, _ = service.sample_image(entry)
    for url in (sample["preview"], service.png(original)):
        data = base64.b64decode(url.split(",", 1)[1])
        assert marker.encode() not in data
        with Image.open(io.BytesIO(data)) as decoded:
            assert "Comment" not in decoded.info


def test_inference_failure_recovers_without_sensitive_logging(client, monkeypatch, caplog):
    marker = "synthetic-private-canary"

    def fail(item):
        raise RuntimeError(marker)

    monkeypatch.setattr(service, "predict", fail)
    response = client.post("/api/predict/", {"sample_id": "fixture"}, format="json")
    assert response.status_code == 503
    assert "api_resource_unavailable" in caplog.text
    assert marker not in caplog.text and marker.encode() not in response.content
    monkeypatch.setattr(service, "predict", lambda item: {"sample_id": item["sample_id"]})
    assert client.post("/api/predict/", {"sample_id": "fixture"}, format="json").status_code == 200


def test_https_gateway_behavior(client, settings):
    settings.SECURE_SSL_REDIRECT = True
    settings.SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
    settings.SECURE_HSTS_SECONDS = 31536000
    assert client.get("/api/model-info/").status_code == 301
    response = client.get("/api/model-info/", HTTP_X_FORWARDED_PROTO="https")
    assert response.status_code == 200
    assert "max-age=31536000" in response["Strict-Transport-Security"]
