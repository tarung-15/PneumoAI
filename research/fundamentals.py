"""Check a hand-derived convolution and an SGD update on a synthetic example."""
import numpy as np
import tensorflow as tf


def main():
    image = tf.reshape(tf.range(1, 17, dtype=tf.float32), (1, 4, 4, 1))
    kernel = tf.reshape(tf.constant([1., 0., 0., -1.]), (2, 2, 1, 1))
    features = tf.nn.conv2d(image, kernel, strides=1, padding="VALID")
    np.testing.assert_allclose(features, -5.)
    assert features.shape == (1, 3, 3, 1)
    activation = tf.nn.relu(-features)
    pooled = tf.nn.max_pool2d(activation, 2, 1, "VALID")
    assert pooled.shape == (1, 2, 2, 1)
    x = tf.reduce_mean(pooled)
    w = tf.Variable(0.)
    with tf.GradientTape() as tape:
        z = x * w
        loss = tf.nn.sigmoid_cross_entropy_with_logits(labels=1., logits=z)
    gradient = tape.gradient(loss, w)
    np.testing.assert_allclose(gradient, -2.5)
    w.assign_sub(0.1 * gradient)
    after = tf.nn.sigmoid_cross_entropy_with_logits(labels=1., logits=x * w)
    assert after < loss
    print(f"Feature shape {features.shape}; pooled shape {pooled.shape}")
    print(f"BCE {float(loss):.6f} -> {float(after):.6f}; gradient {float(gradient):.2f}")


if __name__ == "__main__":
    main()
