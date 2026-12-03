FROM python:3.11-slim@sha256:61e01f72680f86a5279ad510818ab7b2ee9f049822589d4e34e33e044360356c
ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 TF_CPP_MIN_LOG_LEVEL=2
WORKDIR /workspace
COPY requirements-linux.lock .
RUN python -m pip install -q -r requirements-linux.lock && python -m pip check
ENV TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=2 HOME=/tmp MODEL_BUNDLE_DIR=/model PORT=8000
COPY backend backend
COPY pneumoai_core pneumoai_core
COPY reports/evaluation/results.json reports/evaluation/operating_points.json reports/evaluation/
USER 65532:65532
EXPOSE 8000
HEALTHCHECK --start-period=90s --interval=30s --timeout=15s CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ['PORT']+'/api/health/',timeout=12).read()" || exit 1
CMD ["sh","-c","exec gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 2 --timeout 120 --worker-tmp-dir /tmp backend.wsgi:application"]
