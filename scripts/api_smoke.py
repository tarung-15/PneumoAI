"""Loopback HTTP verification with an isolated private validation fixture."""
import base64
import hashlib
import io
import json
import os
import secrets
import tempfile
from pathlib import Path
from threading import Thread
from urllib.request import Request, urlopen
from wsgiref.simple_server import make_server

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import logit

from pneumoai_core.calibration import calibrated_scores


def main():
    os.environ.setdefault("DJANGO_SECRET_KEY", secrets.token_urlsafe(48))
    os.environ["DJANGO_ALLOWED_HOSTS"] = "127.0.0.1"
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        os.environ["PNEUMOAI_SAMPLE_DIR"] = directory
        from backend.wsgi import application
        from backend.service import point

        row = pd.read_csv("artifacts/vgg-search-v1/validation_predictions.csv").iloc[0]
        image = np.load(Path("artifacts/rsna-v1/images") / f"{row.key}.npy")
        path = root / "private-fixture.png"
        Image.fromarray(image.squeeze()).save(path)
        item = dict(sample_id="private-fixture", approved=True, attribution="Local test",
                    modifications="Research tensor", sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        (root / "samples.json").write_text(json.dumps([item]))
        with make_server("127.0.0.1", 0, application) as server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            base = f"http://127.0.0.1:{server.server_port}/api/"
            try:
                for endpoint in ("health", "samples", "model-info", "metrics"):
                    with urlopen(base + endpoint + "/", timeout=180) as response:
                        assert response.status == 200 and json.load(response)
                payload = json.dumps({"sample_id": "private-fixture"}).encode()
                request = Request(base + "predict/", data=payload,
                                  headers={"Content-Type": "application/json"})
                with urlopen(request, timeout=180) as response:
                    result = json.load(response)
                expected = calibrated_scores(logit(row.score), point()["calibration"])
                np.testing.assert_allclose(result["score"], expected, atol=1e-5)
                for name in ("original", "heatmap", "overlay"):
                    data = base64.b64decode(result[name].split(",", 1)[1], validate=True)
                    with Image.open(io.BytesIO(data)) as panel:
                        assert panel.size == (224, 224)
                        panel.verify()
                print("Five local HTTP endpoints verified. Frozen validation score reproduced.")
            finally:
                server.shutdown()
                worker.join()


if __name__ == "__main__":
    main()
