"""Frozen VGG16 feature extraction followed by bounded block-5 fine-tuning."""
import argparse
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from tensorflow import keras

from pneumoai_core.models import vgg16, unfreeze_vgg_block5
from research.deep_training import fit_stage, load_partition, scores
from research.learning_curves import plot


def extract(model, gray, batch=8):
    backbone = model.get_layer("vgg16")
    extractor = keras.Model(backbone.input, [
        backbone.get_layer("block4_pool").output, backbone.output])
    maps = np.empty((len(gray), 14, 14, 512), dtype=np.float32)
    vectors = np.empty((len(gray), 512), dtype=np.float32)
    for start in range(0, len(gray), batch):
        rgb = np.repeat(gray[start:start + batch], 3, axis=-1).astype(np.float32)
        centered = model.get_layer("imagenet_centering")(rgb)
        lower, upper = extractor(centered, training=False)
        maps[start:start + len(rgb)] = lower.numpy()
        vectors[start:start + len(rgb)] = tf.reduce_mean(upper, axis=(1, 2)).numpy()
        if start % 128 == 0:
            print(f"Cached {min(start + batch, len(gray))}/{len(gray)} images", flush=True)
    return maps, vectors


def head(model):
    inputs = keras.Input((512,))
    x = model.get_layer("dropout")(inputs)
    return keras.Model(inputs, model.get_layer("logit")(x))


def upper_block(model):
    inputs = keras.Input((14, 14, 512))
    x = inputs
    for layer in model.get_layer("vgg16").layers:
        if layer.name.startswith("block5_"):
            x = layer(x)
    for name in ("pool", "dropout", "logit"):
        x = model.get_layer(name)(x)
    return keras.Model(inputs, x)


def metrics(labels, predictions):
    return dict(validation_average_precision=float(average_precision_score(labels, predictions)),
                validation_roc_auc=float(roc_auc_score(labels, predictions)),
                validation_bce=float(log_loss(labels, predictions, labels=[0, 1])))


def run(cohort, output):
    keras.utils.set_random_seed(42)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    frames, images = {}, {}
    for part in ("train", "validation"):
        frames[part], images[part] = load_partition(cohort, part)
    if set(frames["train"].patient) & set(frames["validation"].patient):
        raise ValueError("Patient overlap")
    output.mkdir(parents=True, exist_ok=False)
    config = dict(seed=42, head_epochs=20, head_lr=0.001, finetune_epochs=4,
                  finetune_lr=0.00001, finetune_block="block5", batch=16,
                  augment=False, tensorflow=tf.__version__, keras=keras.__version__,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  cohort_seal_sha256=hashlib.sha256((cohort / "seal.json").read_bytes()).hexdigest())
    (output / "config.json").write_text(json.dumps(config, indent=2))
    start = time.perf_counter()
    full = vgg16()
    maps, vectors = {}, {}
    for part in frames:
        maps[part], vectors[part] = extract(full, images[part])
    cache_seconds = time.perf_counter() - start
    frozen_dir = output / "frozen"
    frozen_dir.mkdir()
    trained = fit_stage(
        head(full), vectors["train"], frames["train"].label.to_numpy(),
        vectors["validation"], frames["validation"].label.to_numpy(),
        frozen_dir, 20, 1e-3, 16)
    full.get_layer("logit").set_weights(trained.get_layer("logit").get_weights())
    frozen_scores = scores(trained, vectors["validation"])
    full.save(output / "frozen.keras")
    frozen_metrics = metrics(frames["validation"].label, frozen_scores)
    frames["validation"].assign(score=frozen_scores).to_csv(
        frozen_dir / "validation_predictions.csv", index=False)
    plot(frozen_dir)
    del trained, vectors

    unfreeze_vgg_block5(full)
    fine_dir = output / "finetuned"
    fine_dir.mkdir()
    trained = fit_stage(
        upper_block(full), maps["train"], frames["train"].label.to_numpy(),
        maps["validation"], frames["validation"].label.to_numpy(),
        fine_dir, 4, 1e-5, 16)
    fine_scores = scores(trained, maps["validation"])
    for layer in full.get_layer("vgg16").layers:
        if layer.name.startswith("block5_") and layer.get_weights():
            layer.set_weights(trained.get_layer(layer.name).get_weights())
    full.get_layer("logit").set_weights(trained.get_layer("logit").get_weights())
    full.save(output / "finetuned.keras")
    fine_metrics = metrics(frames["validation"].label, fine_scores)
    frames["validation"].assign(score=fine_scores).to_csv(
        fine_dir / "validation_predictions.csv", index=False)
    plot(fine_dir)
    choice = "finetuned" if fine_metrics["validation_average_precision"] > frozen_metrics[
        "validation_average_precision"] else "frozen"
    shutil.copyfile(output / f"{choice}.keras", output / "best.keras")
    predictions = fine_scores if choice == "finetuned" else frozen_scores
    restored = keras.models.load_model(output / "best.keras", compile=False)
    check = np.repeat(images["validation"][:2], 3, axis=-1)
    np.testing.assert_allclose(scores(restored, check), predictions[:2], atol=1e-4, rtol=1e-4)
    frames["validation"].assign(score=predictions).to_csv(
        output / "validation_predictions.csv", index=False)
    report = dict(frozen=frozen_metrics, finetuned=fine_metrics, selected=choice,
                  seconds=time.perf_counter()-start, cache_seconds=cache_seconds,
                  parameters=restored.count_params(), bytes=(output / "best.keras").stat().st_size,
                  model_sha256=hashlib.sha256((output / "best.keras").read_bytes()).hexdigest(),
                  reload_cached_parity="passed")
    (output / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cohort", type=Path)
    p.add_argument("output", type=Path)
    run(**vars(p.parse_args()))
