# Delivery plan

## Phase 1 objective and requirements

Define the population, label, public interface, research protocol and measurable release gates before downloading or training. Architecture decisions and their acceptance tests are in ARCHITECTURE.md. Source records are in DATASET_CARD.md. Freeze the experimental decision protocol in EXPERIMENTS.md before fitting models.

## Milestones and evidence required to advance

| Phase | Work | Verification artifact |
|---|---|---|
|1|Requirements and architecture|Cross-linked requirements, audit plan, budgets, API and release criteria reviewed|
|2|Environment and GitHub|Clean checkout, Windows CPU and Linux runtime smoke tests, dependency locks and Git remote|
|3|DL fundamentals|Worked tensor shapes, parameter counts, gradients and small-batch learning check|
|4|Collection and EDA|Archive checksum, decoded dimensions, class counts, representative development montage, corruption and duplicate ledger|
|5|Preprocessing and splits|Identity evidence, group-disjoint manifest, test seal, transform parity and training-only augmentation tests|
|6|Random Forest|HOG pipeline, grouped tuning, repeatable validation baseline|
|7|Custom CNN|Learning curves, checkpoint recovery, measured validation predictions|
|8|Transfer learning|Frozen-head and fine-tuned VGG16 comparisons|
|9|Optimization|Bounded search log including unsuccessful trials and selection decision|
|10|Evaluation|Locked operating point, single final internal test report, intervals, calibration, external assessment or documented access gap|
|11|Grad-CAM|Original, heatmap, overlay, class-specific gradients and error examples|
|12|Failure analysis|Confident errors, subgroup/shift and shortcut reports, residual risk register|
|13|Django API|Five endpoint contracts tested against the versioned bundle|
|14|React UI|Eight accessible responsive views and failure states|
|15|Integration|Browser selects real sample and receives matching version, image and explanation|
|16|Testing and security|Pytest, Postman collection, frontend tests, dependency and privacy checks|
|17|Docker and CI/CD|Reproducible production builds, Compose smoke test, gated deployment and rollback|
|18|Public deployment|Timestamped external HTTPS browser and API tests, cold and warm measurements|
|19|Documentation|Reproducible notebooks, installation, attribution, limitations and evidence-linked reports|
|20|Interview preparation|Verified resume statements and project-specific worked questions|

Each implementation milestone records objective, concepts, decisions, tools, steps, file paths, code explanation, run commands, expected output, verification, failure analysis, checklist, suggested commit and status. Report observed outcomes separately from expectations.

## Proposed repository structure

Root governance files sit beside research/ (audit, splits, features, training, evaluation, explainability), notebooks/ (Colab entry points), pneumoai_core/ (shared transforms, contracts and bundle validation), backend/ (Django settings, API and inference), frontend/ (React views), tests/ (fixtures and integration), postman/, deploy/ and .github/workflows/. Local data/ and artifacts/ are excluded from Git. Publish approved samples and versioned artifacts with attribution through an explicit release process.

## Resource assumptions

Estimate 100–160 focused hours across 8–12 part-time weeks, with 20–35 hours for setup and data audit, 35–55 for experiments, 25–40 for integration and 20–30 for verification and release. Patient linkage and external access can extend the calendar. Suggested local capacity is 64-bit Windows, 4 CPU cores, 8 GB RAM (16 GB preferred for Docker), and 15 GB free disk. Local GPU optional. Train using interruptible Colab GPU and persist manifests, histories and checkpoints between sessions. Measure actual storage, runtime and memory in each environment.

Target Python 3.11 on Linux CPU production and Colab-compatible Python for notebooks, Django 5.2 LTS with DRF, TensorFlow with its compatible Keras, NumPy, pandas, scikit-learn, scikit-image HOG, Pillow, headless OpenCV, Matplotlib, Seaborn and pytest. Use a supported Node LTS satisfying Vite's 22.12+ line, npm lockfile, React and Bootstrap. Keep research dependencies out of production. Resolve platform-specific locks against the actual notebook image, run pip check, import, one training step, save/reload with gradients, and compare CPU outputs before accepting versions. Modern native Windows TensorFlow GPU is unsupported. See [TensorFlow](https://www.tensorflow.org/install/pip), [DRF](https://www.django-rest-framework.org/), [Vite](https://vite.dev/guide/) and [Colab resource policy](https://research.google.com/colaboratory/faq.html).

Target zero incremental spend with free Colab and Vercel Hobby for a personal noncommercial static UI. Render free backend has 512 MB and 0.1 CPU and sleeps when idle. Attempt only after measuring the container under those limits. A new Hugging Face Docker Space requires a paid plan even though CPU Basic (2 vCPU, 16 GB) has zero hourly compute cost. Personal PRO is listed at USD 9/month. Recheck price and eligibility at deployment and obtain budget approval before any paid provisioning. No uptime guarantee or domain purchase assumed. [Vercel](https://vercel.com/docs/plans/hobby), [Render resources](https://render.com/docs/compute-plans), [Render free limits](https://render.com/docs/free), [Spaces terms](https://huggingface.co/docs/hub/spaces-gpus), [PRO](https://huggingface.co/Pro).

The active dataset is now pediatric RSNA with official NIH patient linkage. The earlier Kaggle and PediCXR reviews remain provenance records. Phases 4 and 5 have been repeated for RSNA, and the first phase-6 baseline is complete. CNN and VGG16 development follow the sealed RSNA split.

The current release objective is a local Docker demonstration. Public hosting is deferred at the owner's request. See [current status](PROJECT_STATUS.md) for completed model, evaluation and application milestones.
