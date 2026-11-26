# Architecture and acceptance contract

## Research and serving paths

Versioned archive → immutable inventory → audited patient/duplicate groups → sealed manifests → training-only transforms → three candidate pipelines → validation selection and calibration → locked model bundle → independent evaluation. Export model checksum, transform version, input scale, label map, operating threshold, uncertainty policy, metrics, source revision and sample approvals together.

Browser → React static site → HTTPS DRF API → allowlisted sample registry → shared preprocessing → verified process-resident CPU model → JSON result and explanation. Browser renders the reviewed original, heatmap, overlay, score, class, model version, inference time and educational report. No user accounts, clinical history or durable request images. Omit PostgreSQL until a persistence requirement exists.

## Endpoint contracts

| Method and path | Success | Guard or failure |
|---|---|---|
|POST /api/predict/|JSON sample_id resolves to a packaged reviewed image. Return sample_id, class, score, threshold, status, version, timing, explanation and research notice.|Reject unknown fields, IDs, URLs, paths, binary/multipart and oversize bodies before image decoding. 400, 404, 413, 415, 429 or 503 as appropriate.|
|GET /api/metrics/|Versioned measured internal and external results with datasets, intervals and operating point|Mark unavailable evidence explicitly|
|GET /api/model-info/|Model family, version, population, transforms, score meaning and limitations|Public fields allowlist|
|GET /api/samples/|Opaque IDs, approved previews, attribution and modifications|Only reviewed de-identified samples|
|GET /api/health/|Readiness, loaded version|503 on missing, mismatched or unusable artifact|

Public request JSON proposal ≤2 KiB. Private curation accepts verified single-frame PNG/JPEG ≤10 MiB and ≤16 MP, with bounded decoding, metadata removal and manual inspection for burned-in identity. Quarantine failures. Never fetch caller-supplied URLs. Limit origin to deployed UI, set explicit hosts, DEBUG off, secrets via environment, TLS, bounded inference concurrency and edge/request rate limits. DRF throttling alone cannot protect CPU or bandwidth. Monitor request counts, status, duration and memory without payloads or medical images. Review hosting access-log retention.

## Interfaces and operational acceptance

Eight React views: home, prediction, samples, performance, comparison, project, dataset/methodology and limitations. Render keyboard-operable controls, labelled figures, equivalent textual results, visible focus, narrow-screen layout, accessible loading and retry states. Test unsupported IDs, uncertainty, stale model versions and cold starts. Uncertainty near a threshold requires validation. Scores cannot identify arbitrary out-of-distribution images.

Linux container with Gunicorn and one model per worker. Start with one warm worker and bounded CPU threads. Measure process RSS and peak Grad-CAM memory before choosing host or increasing workers. Proposed warm p95 target ≤5 s for one request at a time over 100 representative calls on the selected tier. Report cold start separately. Require headroom of at least 20% against host memory limit in the benchmark, exact sample/model attribution and zero raw clinical payloads in application logs. These budgets are proposed engineering criteria.

CI gates: lint, pytest, frontend build/tests, golden transform parity, dependency and container scanning, image build, test corrupt/missing bundle, Postman and browser smoke checks. Pin release by digest. Deploy after checks, probe public HTTPS from outside the host and exercise all five endpoints plus sample selection and error handling. Roll back to the previous verified digest if smoke checks fail. Record URL, timestamp and revision. Collect aggregate errors and readiness failures.

## Failure review

|Problem and consequence|Detection|Mitigation|Verification|
|---|---|---|---|
|Patient or duplicate leakage inflates scores|Group intersection, pixel hashes and nearest-image review|Quarantine ambiguous groups and remove development overlaps|Zero overlapping verified groups or confirmed duplicate edges|
|Imbalance hides missed negatives|Compare majority baseline, sensitivity, specificity and PR by class|Training-fold weighting and validation threshold|Publish absolute errors, denominators and intervals|
|Overfit or underfit|Compare learning curves, simple baseline, tiny-batch fit and seed variation|Adjust regularization or capacity on development data|Repeat grouped validation with fixed budgets|
|Markers, borders or scanner drive classification|Review confident errors and paired border-masking sensitivity on development set|Compare consistent preprocessing and report residual effect|Repeat predefined perturbations across classes and sites|
|Shift, calibration drift or confident mistakes|Independent cohort, reliability bins and error gallery|Restrict population, label support limits, measure abstention|Separate cohort reports with coverage and error counts|
|Hostile or identifying inputs|Safe invalid fixtures and synthetic metadata canaries|JSON-only public interface, sample review and bounds|API rejects files, logs omit canaries|
|Abuse exhausts CPU|Bounded local concurrency tests and timing|Rate limit, bounded queue, deadlines|Observe overload response and recovery|
|Vulnerable dependencies or corrupt release|Advisory scans, checksum and load tests|Update locks, rebuild, deny startup on mismatch|Repeat CI, readiness and rollback drill|
|Cold start or RAM exhaustion|Measure peak RSS, cold/warm timings on target host|Single worker, small image, bounded concurrency or resize hosting|External smoke tests after idle restart|
|Medical overinterpretation|Review interface language and report exports|Label outputs as dataset predictions, include limitations beside score and saliency|Review each public prediction surface and sample report|

Any clinical-use proposal requires a separate intended use, representative multisite and prospective clinical validation, human factors evaluation, privacy and risk management, quality systems, monitoring and jurisdiction-specific regulatory review. This release authorizes educational demonstration only.

## Active RSNA task

The active primary cohort is the under-18 subset of the labeled RSNA Stage 2 pool. Positive means Lung Opacity. Negative includes Normal and No Lung Opacity / Not Normal. NIH patient linkage groups repeated examinations before splitting. Seed-42 partitions allocate about 60% training, 10% validation, 10% calibration and 20% independent testing. Challenge test images lack local reference outcomes and are excluded from scored evaluation. Custom CNN and VGG16 export logits with model-owned preprocessing; API scores apply sigmoid. Clinical diagnoses are outside the prediction target.
