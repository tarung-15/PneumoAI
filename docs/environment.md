# Reproduce the environment

Use Python 3.11 and a supported Node runtime ≥22.12. Windows CPU and Linux Docker are separate lock targets. The repository's requirements.txt lists project requirements. The platform freeze files capture the versions installed in the verified research environments.

## Windows PowerShell

From the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-windows.lock
.\.venv\Scripts\python -m pip check
.\.venv\Scripts\python scripts/check_environment.py
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend ls --depth=0
```

If Python imports a package from a different installation, use the explicit interpreter path above. If Docker reports a missing Linux-engine named pipe, Docker Desktop has not started its Linux daemon. Run `docker desktop start`, wait for `docker info`, then retry.

## Linux CPU

```powershell
docker build -f deploy/Dockerfile.environment -t pneumoai-env .
docker run --rm pneumoai-env
```

The smoke test fits a one-unit head on synthetic constant pixels, computes the gradient of its score with respect to the input, saves the model and checks the reloaded output numerically. It uses a 32×32 test input to keep the test inexpensive. Research training uses 224×224 radiographs. Smoke-test loss has no research interpretation.

## Colab

Inspect the managed runtime first:
```python
import platform
import tensorflow as tf
print(platform.python_version(), tf.__version__, tf.config.list_physical_devices("GPU"))
```
From a checked-out repository, run `%run scripts/check_environment.py` in a compatible environment. Save the actual runtime freeze with each experiment. Do not install the Windows lock into a Colab runtime.
