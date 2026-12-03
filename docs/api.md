# Phase 13 Django REST API

Run commands from the repository root. Install the Windows lock following [environment setup](environment.md). Use the frozen best.keras from artifacts/vgg-search-v1. The checked-in catalog is empty because public sample approval is pending.

~~~powershell
$env:DJANGO_SETTINGS_MODULE = 'backend.settings'
$env:DJANGO_SECRET_KEY = (.\.venv\Scripts\python -c "import secrets; print(secrets.token_urlsafe(48))")
.\.venv\Scripts\python -m django check
.\.venv\Scripts\python -m django runserver 127.0.0.1:8000 --noreload
~~~

In another PowerShell window run the following checks. Health performs the first model load and may take time on CPU.

~~~powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health/
Invoke-RestMethod http://127.0.0.1:8000/api/model-info/
Invoke-RestMethod http://127.0.0.1:8000/api/metrics/
Invoke-RestMethod http://127.0.0.1:8000/api/samples/
.\.venv\Scripts\python -m pytest -q tests
~~~

POST /api/predict/ accepts JSON containing exactly one sample_id. With the shipped catalog, a valid unknown ID returns 404. An approved entry returns the model version, class, calibrated opacity score, threshold, inference time, uncertainty notice and three metadata-stripped PNG data URLs. Inference time measures model and gradient calculation on the prepared tensor. A flat heatmap has an explicit status.

For private curation set PNEUMOAI_SAMPLE_DIR to a trusted directory containing samples.json and reviewed PNG files. Each catalog entry requires sample_id (lowercase ASCII letters, digits or hyphens), approved (true), sha256 of the image bytes, attribution and modifications. Name the PNG after its ID. Review permission, de-identification and visible annotations before adding any public sample. The catalog and model directory must be read-only for the serving process. Packaging an approved image is a separate release decision.

The service loads a checksum-verified checkpoint once per process under a lock. Inference admission permits one active prediction per worker. GET /api/health/ reports model readiness and approved sample count independently. A 503 can indicate a missing checkpoint, digest mismatch, invalid catalog or occupied inference slot. Restore matching artifacts or retry a busy worker. DRF per-client throttles return 429. Use one worker initially, enforce request size, trusted forwarding, TLS and rate limits at the hosting gateway, and check its log retention at deployment. The service requires no database.

**Interview question.** Why return the threshold with the score? The frozen operating point was chosen on a separate calibration cohort and is 0.08650. Comparing the score to 0.5 in a browser would produce different labels. Clients should display the decision returned by the API. The score provides no validated disease probability or out-of-distribution detection.

Import [the Postman collection](PneumoAI.postman_collection.json) for interactive requests. Its default prediction verifies an unapproved ID returns 404. The private HTTP smoke check runs with the real checkpoint and a temporary local validation fixture using `.\.venv\Scripts\python -m scripts.api_smoke`.
