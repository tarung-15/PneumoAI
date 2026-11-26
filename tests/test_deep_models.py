import numpy as np
import tensorflow as tf
from tensorflow import keras

from pneumoai_core.models import VGGPreprocessing, custom_cnn, unfreeze_vgg_block5, vgg16


def test_logits_gradient_and_reload(tmp_path):
    keras.utils.set_random_seed(42)
    model = custom_cnn()
    image = tf.random.uniform((1, 224, 224, 1), maxval=255)
    with tf.GradientTape() as tape:
        tape.watch(image)
        before = model(image, training=False)
    grad = tape.gradient(before, image)
    assert before.shape == (1, 1)
    assert np.isfinite(grad.numpy()).all()
    path = tmp_path / "cnn.keras"
    model.save(path)
    loaded = keras.models.load_model(path)
    np.testing.assert_allclose(before, loaded(image), atol=1e-6)


def test_vgg_transform_and_freeze_contract():
    pixel = tf.constant([[[[10., 20., 30.]]]])
    np.testing.assert_allclose(
        VGGPreprocessing()(pixel), [[[[30-103.939, 20-116.779, 10-123.68]]]], atol=1e-5)
    model = vgg16(weights=None)
    assert len(model.trainable_weights) == 2
    unfreeze_vgg_block5(model)
    assert model.get_layer("vgg16").get_layer("block5_conv1").trainable
    assert not model.get_layer("vgg16").get_layer("block4_conv3").trainable
