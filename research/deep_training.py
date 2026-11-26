"""Fit a bounded experiment using sealed development manifests."""
import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from tensorflow import keras

from pneumoai_core.models import custom_cnn, vgg16
from research.augmentation import augment_training_image


def load_partition(cohort, part):
    if part not in {"train", "validation"}:
        raise ValueError("This experiment only reads development partitions")
    path = cohort / f"{part}.csv"
    seal = json.loads((cohort / "seal.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != seal["partitions"][part]["sha256"]:
        raise ValueError("Manifest differs from the cohort seal")
    frame = pd.read_csv(path, dtype={"patient": str, "group": str})
    images = np.stack([np.load(cohort / "images" / f"{key}.npy") for key in frame.key])
    if images.shape != (len(frame), 224, 224, 1) or images.dtype != np.uint8:
        raise ValueError("Unexpected image tensor")
    return frame, images


def scores(model, images, batch_size=8):
    logits = np.concatenate([
        model(images[i:i + batch_size].astype(np.float32), training=False).numpy().ravel()
        for i in range(0, len(images), batch_size)
    ])
    return tf.math.sigmoid(logits).numpy()


def compile_model(model, learning_rate):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss=keras.losses.BinaryCrossentropy(from_logits=True),
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.)])


class ValidationAP(keras.callbacks.Callback):
    def __init__(self, images, labels):
        super().__init__()
        self.images, self.labels = images, labels

    def on_epoch_end(self, epoch, logs=None):
        logs["val_average_precision"] = float(average_precision_score(
            self.labels, scores(self.model, self.images)))
        print(f"Validation average precision {logs['val_average_precision']:.6f}", flush=True)


def dataset(images, labels, training, batch, augment=False, seed=42):
    if augment and not training:
        raise ValueError("Augmentation requires training data")
    rng = np.random.default_rng(seed)
    def generate():
        order = np.arange(len(images))
        if training:
            rng.shuffle(order)
        for i in order:
            image = images[i].astype(np.float32)
            if augment:
                image = augment_training_image(image, "train", rng)
            yield image, np.float32(labels[i])
    ds = tf.data.Dataset.from_generator(
        generate, output_signature=(
            tf.TensorSpec(images.shape[1:], tf.float32), tf.TensorSpec((), tf.float32)))
    ds = ds.apply(tf.data.experimental.assert_cardinality(len(images)))
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    return ds.batch(batch).with_options(options).prefetch(1)


def fit_stage(model, train_images, labels, val_images, val_labels, output,
              epochs, learning_rate, batch, augment=False, seed=42):
    compile_model(model, learning_rate)
    ap = ValidationAP(val_images, val_labels)
    callbacks = [
        ap,
        keras.callbacks.ModelCheckpoint(
            output / "best.keras", monitor="val_average_precision", mode="max", save_best_only=True),
        keras.callbacks.EarlyStopping(
            monitor="val_average_precision", mode="max", patience=4, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7),
        keras.callbacks.CSVLogger(output / "history.csv"),
        keras.callbacks.TerminateOnNaN(),
    ]
    counts = np.bincount(labels.astype(int), minlength=2)
    weights = {i: len(labels) / (2 * int(n)) for i, n in enumerate(counts)}
    model.fit(
        dataset(train_images, labels, True, batch, augment, seed),
        validation_data=dataset(val_images, val_labels, False, batch),
        epochs=epochs, callbacks=callbacks, class_weight=weights, verbose=2, shuffle=False)
    return keras.models.load_model(output / "best.keras", compile=False)


def run(cohort, output, family="cnn", epochs=12, batch=16, augment=False,
        seed=42, learning_rate=1e-3, initial_model=None):
    keras.utils.set_random_seed(seed)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    output.mkdir(parents=True, exist_ok=False)
    frames, images = {}, {}
    for part in ("train", "validation"):
        frames[part], images[part] = load_partition(cohort, part)
    if set(frames["train"].patient) & set(frames["validation"].patient):
        raise ValueError("Patient overlap")
    if family == "vgg16":
        images = {k: np.repeat(v, 3, axis=-1) for k, v in images.items()}
    config = dict(family=family, epochs=epochs, batch=batch, augment=augment, seed=seed,
                  learning_rate=learning_rate, python=platform.python_version(),
                  tensorflow=tf.__version__, keras=keras.__version__,
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  cohort_seal_sha256=hashlib.sha256((cohort / "seal.json").read_bytes()).hexdigest())
    if initial_model is not None:
        if family != "cnn":
            raise ValueError("Checkpoint continuation supports the custom CNN")
        config["initial_model_sha256"] = hashlib.sha256(initial_model.read_bytes()).hexdigest()
        config["optimizer_state"] = "fresh Adam"
    (output / "config.json").write_text(json.dumps(config, indent=2))
    start = time.perf_counter()
    if initial_model is None:
        model = custom_cnn() if family == "cnn" else vgg16()
    else:
        model = keras.models.load_model(initial_model, compile=False)
        if model.input_shape != (None, 224, 224, 1) or model.output_shape != (None, 1):
            raise ValueError("Unexpected checkpoint input/output contract")
    model = fit_stage(model, images["train"], frames["train"].label.to_numpy(),
                      images["validation"], frames["validation"].label.to_numpy(),
                      output, epochs, learning_rate, batch, augment, seed)
    score = scores(model, images["validation"])
    frame = frames["validation"].assign(score=score)
    frame.to_csv(output / "validation_predictions.csv", index=False)
    metrics = dict(validation_average_precision=average_precision_score(frame.label, score),
                   validation_roc_auc=roc_auc_score(frame.label, score),
                   validation_bce=log_loss(frame.label, score, labels=[0, 1]),
                   seconds=time.perf_counter()-start, parameters=model.count_params(),
                   bytes=(output / "best.keras").stat().st_size)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cohort", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--family", choices=["cnn", "vgg16"], default="cnn")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--augment", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--initial-model", type=Path)
    run(**vars(p.parse_args()))
