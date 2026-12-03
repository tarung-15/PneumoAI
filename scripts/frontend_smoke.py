"""Exercise the built React application and real API on an ephemeral local origin."""
import hashlib
import io
import json
import mimetypes
import os
import secrets
import subprocess
import tempfile
from pathlib import Path
from threading import Thread
from wsgiref.simple_server import make_server

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import logit

from pneumoai_core.calibration import calibrated_scores


def main():
    dist = Path("frontend/dist").resolve(strict=True)
    os.environ["DJANGO_ALLOWED_HOSTS"] = "127.0.0.1"
    os.environ.setdefault("DJANGO_SECRET_KEY", secrets.token_urlsafe(48))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        root = Path(directory)
        os.environ["PNEUMOAI_SAMPLE_DIR"] = directory
        from backend.wsgi import application
        from backend.service import point

        catalog = root / "samples.json"
        catalog.write_text("[]")
        row = pd.read_csv("artifacts/vgg-search-v1/validation_predictions.csv").iloc[0]
        pixels = np.load(Path("artifacts/rsna-v1/images") / f"{row.key}.npy")
        buffer = io.BytesIO()
        Image.fromarray(pixels.squeeze()).save(buffer, format="PNG")
        image = buffer.getvalue()
        expected = calibrated_scores(logit(row.score), point()["calibration"])

        def app(environ, respond):
            route = environ["PATH_INFO"]
            if route.startswith("/api/"):
                return application(environ, respond)
            file = (dist / (route.lstrip("/") or "index.html")).resolve()
            if not file.is_relative_to(dist) or not file.is_file():
                respond("404 Not Found", [])
                return [b""]
            mime = "text/javascript" if file.suffix == ".js" else mimetypes.guess_type(file)[0]
            respond("200 OK", [("Content-Type", mime or "application/octet-stream")])
            return [file.read_bytes()]

        with make_server("127.0.0.1", 0, app) as server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                cmd = ["node", "frontend/tests/browser.mjs", f"http://127.0.0.1:{server.server_port}/",
                       str(root / "browser-profile"), str(expected)]
                with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      text=True) as process:
                    for line in process.stdout:
                        print(line.rstrip(), flush=True)
                        if line.strip() == "EMPTY_CATALOG_VERIFIED":
                            (root / "private-fixture.png").write_bytes(image)
                            catalog.write_text(json.dumps([dict(
                                sample_id="private-fixture", approved=True,
                                attribution="Private verification", modifications="Prepared tensor",
                                sha256=hashlib.sha256(image).hexdigest())]))
                            process.stdin.write("ready\n")
                            process.stdin.flush()
                    if process.wait():
                        raise RuntimeError("Browser verification failed")
            finally:
                server.shutdown()
                worker.join()


if __name__ == "__main__":
    main()
