"""Serializable classifiers that own their model-specific intensity transforms."""
import tensorflow as tf
from tensorflow import keras


@keras.utils.register_keras_serializable(package="PneumoAI")
class VGGPreprocessing(keras.layers.Layer):
    def call(self, inputs):
        return keras.applications.vgg16.preprocess_input(inputs)


def custom_cnn():
    inputs = keras.Input((224, 224, 1), name="grayscale_pixels")
    x = keras.layers.Rescaling(1 / 255., name="scale")(inputs)
    for index, filters in enumerate((16, 32, 64, 128), start=1):
        x = keras.layers.Conv2D(
            filters, 3, padding="same", use_bias=False, name=f"block{index}_conv")(x)
        x = keras.layers.BatchNormalization(name=f"block{index}_bn")(x)
        x = keras.layers.ReLU(name=f"block{index}_relu")(x)
        x = keras.layers.MaxPooling2D(name=f"block{index}_pool")(x)
    x = keras.layers.GlobalAveragePooling2D(name="pool")(x)
    x = keras.layers.Dense(32, activation="relu", name="head")(x)
    x = keras.layers.Dropout(0.4, name="dropout")(x)
    logit = keras.layers.Dense(1, name="logit")(x)
    return keras.Model(inputs, logit, name="custom_cnn")


def vgg16(weights="imagenet"):
    inputs = keras.Input((224, 224, 3), name="rgb_pixels")
    x = VGGPreprocessing(name="imagenet_centering")(inputs)
    backbone = keras.applications.VGG16(
        include_top=False, weights=weights, input_shape=(224, 224, 3))
    backbone.trainable = False
    x = backbone(x)
    x = keras.layers.GlobalAveragePooling2D(name="pool")(x)
    x = keras.layers.Dropout(0.4, name="dropout")(x)
    logit = keras.layers.Dense(1, name="logit")(x)
    return keras.Model(inputs, logit, name="pneumoai_vgg16")


def unfreeze_vgg_block5(model):
    backbone = model.get_layer("vgg16")
    backbone.trainable = True
    for layer in backbone.layers:
        layer.trainable = layer.name.startswith("block5_")
