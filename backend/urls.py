from django.urls import path

from .views import Health, Metrics, ModelInfo, Predict, Samples

urlpatterns = [
    path("api/health/", Health.as_view()),
    path("api/metrics/", Metrics.as_view()),
    path("api/model-info/", ModelInfo.as_view()),
    path("api/samples/", Samples.as_view()),
    path("api/predict/", Predict.as_view()),
]
