# Run PneumoAI on your own computer

Start Docker Desktop in Linux container mode. From the project root in PowerShell run

~~~powershell
.\scripts\start-local.ps1
~~~

Open [the local gallery](http://127.0.0.1:8080/#gallery), select **local-true-positive**, then **Analyze sample**. Look for the opacity score, threshold, inference time, image, heatmap and overlay. Next, try **local-false-positive** to see a case where a substantial model score accompanies an incorrect decision. The examples were deliberately selected from the validation set for teaching. Use the independent test page for performance estimates.

The restart command expects this workstation's .venv, validation tensors, validation predictions and frozen VGG checkpoint. For a fresh checkout follow the [environment](environment.md) and [training](deep_training.md) guides. Source control excludes weights, source radiographs and local demonstration images.

The script writes four private PNGs under artifacts/local-demo-samples and starts two containers. Nginx serves the React production bundle and forwards /api/ to Django and Gunicorn. The backend loads the checksum-verified model. Docker binds both published ports to 127.0.0.1. The compose.local.yaml override mounts these examples only for local review. Keep that override private to your own workstation when launching the service.

Check the service or stop the local stack from the project root

~~~powershell
Invoke-RestMethod http://127.0.0.1:8080/api/health/
docker ps --filter label=com.docker.compose.project=pneumoai-release
docker stop pneumoai-release-web-1 pneumoai-release-api-1
~~~

If the browser cannot connect, check that Docker Desktop is running. A missing artifact prevents the backend from becoming ready. Restore the frozen best.keras whose digest is recorded in reports/evaluation/operating_points.json. If the gallery is empty, use the start script so Compose includes the private catalog override.

## Release package

The backend Dockerfile uses the verified Linux Python lock. The image contains the application and aggregate evaluation reports. The checkpoint and private catalog mount read-only at runtime. The frontend Dockerfile builds from its npm lock. The GitHub Actions workflow builds the frontend, checks dependency advisories, runs the Linux tests and scans the backend container. A version tag can publish an image to GHCR. Public application deployment is deferred for local review.

For the study findings and interview preparation, see the [evaluation report](../reports/evaluation/README.md) and [project interview guide](interview.md).
