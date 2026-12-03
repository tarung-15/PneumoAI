"""Stateless API settings. Supply deployment secrets through the environment."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECRET_KEY = os.environ["DJANGO_SECRET_KEY"]
DEBUG = False
ALLOWED_HOSTS = os.getenv("DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1").split(",")
CORS_ALLOWED_ORIGINS = list(filter(None, os.getenv("CORS_ALLOWED_ORIGINS", "").split(",")))
ROOT_URLCONF = "backend.urls"
WSGI_APPLICATION = "backend.wsgi.application"
INSTALLED_APPS = ["rest_framework", "corsheaders"]
MIDDLEWARE = ["django.middleware.security.SecurityMiddleware",
              "corsheaders.middleware.CorsMiddleware",
              "django.middleware.common.CommonMiddleware",
              "django.middleware.clickjacking.XFrameOptionsMiddleware"]
APPEND_SLASH = False
MODEL_BUNDLE_DIR = Path(os.getenv("MODEL_BUNDLE_DIR") or ROOT / "artifacts/vgg-search-v1")
SAMPLE_DIR = Path(os.getenv("PNEUMOAI_SAMPLE_DIR") or ROOT / "backend/catalog")
DATA_UPLOAD_MAX_MEMORY_SIZE = 2048
REST_FRAMEWORK = {
    "DEFAULT_AUTHENTICATION_CLASSES": [],
    "UNAUTHENTICATED_USER": None,
    "DEFAULT_RENDERER_CLASSES": ["rest_framework.renderers.JSONRenderer"],
    "DEFAULT_PARSER_CLASSES": ["rest_framework.parsers.JSONParser"],
    "DEFAULT_THROTTLE_CLASSES": ["rest_framework.throttling.ScopedRateThrottle"],
    "DEFAULT_THROTTLE_RATES": {"read": "120/min", "predict": "10/min"},
    "NUM_PROXIES": int(os.getenv("DJANGO_NUM_PROXIES", "0")),
}
# Enable only behind a TLS gateway that strips and replaces forwarded headers.
if os.getenv("DJANGO_HTTPS_ONLY", "false").lower() == "true":
    SECURE_SSL_REDIRECT = True
    SECURE_HSTS_SECONDS = 31536000
    if os.getenv("DJANGO_TRUST_PROXY_PROTO", "false").lower() == "true":
        SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")

SECURE_CONTENT_TYPE_NOSNIFF = True
SECURE_REFERRER_POLICY = "no-referrer"
# Suppress request-path and exception logging. Views emit fixed event names.
LOGGING = {"version": 1, "disable_existing_loggers": False,
           "handlers": {"discard": {"class": "logging.NullHandler"}},
           "loggers": {name: {"handlers": ["discard"], "propagate": False}
                       for name in ("django.request", "django.server", "django.security")}}
