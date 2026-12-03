"""Check the running loopback release via its browser-facing reverse proxy."""
import base64
import io
import json
from urllib.request import Request, urlopen

from PIL import Image


def fetch(path, data=None):
    payload = None if data is None else json.dumps(data).encode()
    request = Request("http://127.0.0.1:8080" + path, data=payload,
                      headers={"Content-Type": "application/json"} if payload else {})
    with urlopen(request, timeout=120) as response:
        return response.read()


def main():
    assert b'PneumoAI' in fetch("/")
    assert json.loads(fetch("/api/health/"))["status"] == "ready"
    version = json.loads(fetch("/api/model-info/"))["model_version"]
    assert json.loads(fetch("/api/metrics/"))["internal"]["primary"] == version
    samples = json.loads(fetch("/api/samples/"))["samples"]
    expected = {"local-true-positive", "local-false-positive", "local-true-negative",
                "local-false-negative"}
    assert {item["sample_id"] for item in samples} == expected
    for item in samples:
        key = item["sample_id"]
        result = json.loads(fetch("/api/predict/", {"sample_id": key}))
        assert result["sample_id"] == key and result["model_version"] == version
        positive = key.endswith("-positive")
        assert positive == (result["score"] >= result["threshold"])
        assert result["class"] == ("opacity" if positive else "no_annotated_opacity")
        for panel in ("original", "overlay", "heatmap"):
            raw = base64.b64decode(result[panel].partition(",")[2], validate=True)
            with Image.open(io.BytesIO(raw)) as image:
                assert image.format == "PNG" and image.size == (224, 224)
                image.verify()
        print(f"{key}: score={result['score']:.5f}, inference={result['inference_ms']} ms")


if __name__ == "__main__":
    main()
