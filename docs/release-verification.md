# Phase 16 release verification

On 3 December 2026 the Windows environment passed 33 pytest tests and pip check. The Keras serialization checks emitted 24 NumPy deprecation warnings. Pin-specific PyPI advisory lookups covered 65 distinct package/version combinations across both platform locks. No active advisory IDs were returned. npm audit reported zero findings in the frontend lock, including development dependencies. Advisory coverage changes over time. Container OS packages and the hosting gateway require separate checks.

## Reproduce from the repository root

~~~powershell
.\.venv\Scripts\python -m pytest -q tests
.\.venv\Scripts\python -m pip check
.\.venv\Scripts\python scripts/check_advisories.py
npm.cmd --prefix frontend audit
~~~

The advisory script requires network access. It returns a failing exit code for both incomplete lookups and reported advisories. Review affected versions, update the corresponding locks and rerun the model and browser parity checks after any dependency change. The verified research environment installation instructions are in [environment setup](environment.md).

## Findings and checks

| Risk and impact | Detection and mitigation | Verification |
|---|---|---|
| Publication of an unreviewed sample | Resolve only curator-approved identifiers from a trusted local manifest. | An unapproved manifest entry fails closed for both gallery and prediction. Unknown identifiers return 404. |
| Private annotations in a response | Reconstruct displayed images from decoded pixels. Review each sample manually for burned-in text. | A synthetic PNG text marker disappears from the preview and reconstructed original. Burned-in content still needs human review. |
| Errors reveal private data or lock out the next user | Return a generic error, log a fixed event name and release the inference slot in a finally block. | A synthetic exception marker was absent from application logs and response bytes. The next request succeeded. |
| Unintended browser access | Allow specific frontend origins, omit credentials and use explicit hostnames. | Allowed origin received its CORS header. An unrelated origin did not. The anonymous response set no cookies, and an invalid host returned 400. |
| Redirect loop or unsafe forwarded protocol trust | Enable DJANGO_HTTPS_ONLY for production. Set DJANGO_TRUST_PROXY_PROTO only behind a gateway that replaces the incoming protocol header and prevents direct backend access. | Under simulated gateway settings, HTTP redirected and a secure response included HSTS. Verify against actual public HTTPS during deployment. |

CORS affects browser access. Direct API clients can still send requests, so the sample allowlist, throttling and request bounds apply independently. The test suite also exercises busy responses, invalid image formats, oversized public requests, corrupt checkpoints, score calibration and Grad-CAM geometry. Local Django application logging checks do not verify CDN or platform access-log retention. The public sample catalog remains empty.

## Release boundary

The production container, base-image vulnerability scan, hosted HTTPS checks and end-to-end verification through the deployed gateway remain pending. The educational model retains its measured high false-positive rate and has no external clinical validation.
