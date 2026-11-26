"""Cached feature training must preserve the full image model's predictions."""
import numpy as np

from pneumoai_core.models import vgg16, unfreeze_vgg_block5
from research.deep_training import scores
from research.vgg_transfer import extract, head, upper_block


def test_cached_branches_match_full_model():
    model = vgg16(weights=None)
    gray = np.full((1, 224, 224, 1), 128, dtype=np.uint8)
    maps, vectors = extract(model, gray)
    expected = scores(model, np.repeat(gray, 3, axis=-1))
    np.testing.assert_allclose(scores(head(model), vectors), expected, atol=1e-5)
    unfreeze_vgg_block5(model)
    np.testing.assert_allclose(scores(upper_block(model), maps), expected, atol=1e-5)
