import json
import logging

from rest_framework.response import Response
from rest_framework.views import APIView

from . import service

logger = logging.getLogger("pneumoai.api")


class ReadView(APIView):
    throttle_scope = "read"

    def handle_exception(self, exc):
        from rest_framework.exceptions import APIException
        if isinstance(exc, APIException):
            return super().handle_exception(exc)
        logger.error("api_resource_unavailable")
        return Response({"detail": "Research resource unavailable."}, status=503)


class Health(ReadView):
    def get(self, request):
        service.engine()
        entries = service.catalog()
        return Response({"status": "ready", "model_version": service.VERSION,
                         "approved_samples": len(entries)})


class Metrics(ReadView):
    def get(self, request):
        return Response({"internal": service.evaluation(), "external": None})


class ModelInfo(ReadView):
    def get(self, request):
        return Response({"model_version": service.VERSION, "family": "VGG16",
                         "population": "RSNA pediatric frontal radiographs, age under 18",
                         "input": "224x224 letterboxed grayscale repeated across RGB channels",
                         "score": "Calibrated research score for annotated lung opacity",
                         "threshold": service.point()["threshold"],
                         "limitations": ["Frequent false positives", "External performance unknown",
                                         "Grad-CAM cannot establish pneumonia location"],
                         "notice": service.NOTICE})


class Samples(ReadView):
    def get(self, request):
        samples = []
        for key, item in service.catalog().items():
            preview, _, _ = service.sample_image(item)
            preview.thumbnail((224, 224))
            samples.append({"sample_id": key, "preview": service.png(preview),
                            "attribution": item["attribution"], "modifications": item["modifications"]})
        return Response({"samples": samples})


class Predict(ReadView):
    throttle_scope = "predict"

    def post(self, request):
        if request.content_type.partition(";")[0].strip().lower() != "application/json":
            return Response({"detail": "Send JSON with a sample_id."}, status=415)
        # Bound the actual stream even if a gateway omits its length header.
        body = request.read(2049)
        if len(body) > 2048:
            return Response({"detail": "Body exceeds 2048 bytes."}, status=413)
        try:
            data = json.loads(body)
        except (ValueError, UnicodeError, RecursionError):
            return Response({"detail": "Invalid JSON."}, status=400)
        if (not isinstance(data, dict) or set(data) != {"sample_id"}
                or not isinstance(data["sample_id"], str)
                or not service.SAFE_ID.fullmatch(data["sample_id"])):
            return Response({"detail": "Expected one public sample_id."}, status=400)
        item = service.catalog().get(data["sample_id"])
        if item is None:
            return Response({"detail": "Unknown or unapproved sample."}, status=404)
        if not service.inference_lock.acquire(blocking=False):
            return Response({"detail": "Inference busy. Retry shortly."}, status=503)
        try:
            return Response(service.predict(item))
        finally:
            service.inference_lock.release()
