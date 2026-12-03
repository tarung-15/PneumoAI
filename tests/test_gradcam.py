import numpy as np
from tensorflow import keras

from pneumoai_core.gradcam import VGGGradCAM, align_heatmap
from pneumoai_core.models import vgg16
from pneumoai_core.preprocessing import Geometry, model_input


def test_gradcam_class_direction_and_zero_evidence():
    keras.utils.set_random_seed(19)
    model = vgg16(weights=None)
    point = {"calibration": {"slope": 1., "intercept": 0.}, "threshold": 0.}
    gray = np.full((224, 224, 1), 80., np.float32)
    head = model.get_layer("logit")
    kernel, bias = head.get_weights()
    head.set_weights([np.ones_like(kernel), bias])
    cam = VGGGradCAM(model, point)
    positive = cam.explain(gray)
    expected = float(model(model_input(gray, "vgg16")[None], training=False)[0, 0])
    np.testing.assert_allclose(positive.logit, expected, atol=1e-6)
    assert positive.positive and positive.heatmap.shape == (14, 14)
    assert positive.heatmap.max() == 1.
    cam.threshold = 1.
    negative = cam.explain(gray)
    assert not negative.positive and np.all(negative.heatmap == 0)
    head.set_weights([np.zeros_like(kernel), bias])
    assert np.all(cam.explain(gray).heatmap == 0)


def test_heatmap_alignment_removes_padding():
    heat = np.zeros((224, 224), dtype=np.float32)
    heat[56:168] = 1.
    result = align_heatmap(heat, Geometry((400, 200), (0, 56, 224, 168)))
    assert result.shape == (200, 400)
    np.testing.assert_array_equal(result, 1.)
