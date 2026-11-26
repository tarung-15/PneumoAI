"""Bounded development-only VGG head search, augmentation check and fine-tuning."""
import argparse
import gc
import hashlib
import json
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from pneumoai_core.models import vgg16, unfreeze_vgg_block5
from research.augmentation import augment_training_image
from research.deep_training import fit_stage, load_partition, scores
from research.learning_curves import plot
from research.vgg_transfer import extract, metrics, upper_block


def vectors(model, gray):
    backbone = model.get_layer("vgg16")
    output = np.empty((len(gray), 512), dtype=np.float32)
    for start in range(0, len(gray), 8):
        rgb = np.repeat(gray[start:start + 8], 3, axis=-1).astype(np.float32)
        maps = backbone(model.get_layer("imagenet_centering")(rgb), training=False)
        output[start:start + len(rgb)] = tf.reduce_mean(maps, axis=(1, 2)).numpy()
        if start % 128 == 0:
            print(f"Pooled features {min(start+8, len(gray))}/{len(gray)}", flush=True)
    return output


def fit_head(x, y, vx, vy, directory, lr, dropout, seed):
    keras.utils.set_random_seed(seed)
    inputs = keras.Input((512,))
    activations = keras.layers.Dropout(dropout, seed=seed, name="dropout")(inputs)
    model = keras.Model(inputs, keras.layers.Dense(1, name="logit")(activations))
    directory.mkdir()
    trained = fit_stage(model, x, y, vx, vy, directory, 20, lr, 16, seed=seed)
    predictions = scores(trained, vx)
    result = metrics(vy, predictions)
    result.update(learning_rate=lr, dropout=dropout, seed=seed, run=directory.name)
    (directory / "metrics.json").write_text(json.dumps(result, indent=2))
    plot(directory)
    return result


def run(cohort, output):
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    keras.utils.set_random_seed(42)
    output.mkdir(parents=True, exist_ok=False)
    frames, images = {}, {}
    for part in ("train", "validation"):
        frames[part], images[part] = load_partition(cohort, part)
    if set(frames["train"].patient) & set(frames["validation"].patient):
        raise ValueError("Patient overlap")
    config = dict(head_learning_rates=[0.001, 0.0003], dropout=[0.2, 0.4],
                  seeds=[42, 73], head_epoch_cap=20, patience=4,
                  augmentation="one fixed training-only view per image",
                  augmentation_required_mean_ap_gain=0.01,
                  fine_tune_epochs=4, fine_tune_lr=0.00001,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  cohort_sha256=hashlib.sha256((cohort / "seal.json").read_bytes()).hexdigest(),
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  tensorflow=tf.__version__, keras=keras.__version__)
    (output / "config.json").write_text(json.dumps(config, indent=2))
    started = time.perf_counter()
    model = vgg16()
    pooled = {p: vectors(model, images[p]) for p in images}
    y, vy = frames["train"].label.to_numpy(), frames["validation"].label.to_numpy()
    trials = []
    for lr in config["head_learning_rates"]:
        for dropout in config["dropout"]:
            for seed in config["seeds"]:
                name = f"head-lr{lr}-drop{dropout}-seed{seed}"
                trials.append(fit_head(pooled["train"], y, pooled["validation"], vy,
                                       output / name, lr, dropout, seed))
                (output / "trials.json").write_text(json.dumps(trials, indent=2))
    summary = pd.DataFrame(trials).groupby(["learning_rate", "dropout"])[
        "validation_average_precision"].mean().reset_index()
    best = summary.sort_values(["validation_average_precision", "learning_rate", "dropout"],
                               ascending=[False, True, False]).iloc[0]
    lr, dropout = float(best.learning_rate), float(best.dropout)
    baseline_mean = float(best.validation_average_precision)
    rng = np.random.default_rng(42)
    augmented = np.stack([
        augment_training_image(image.astype(np.float32), "train", rng)
        for image in images["train"]])
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for i in range(4):
        axes[0, i].imshow(images["train"][i, ..., 0], cmap="gray", vmin=0, vmax=255)
        axes[1, i].imshow(augmented[i, ..., 0], cmap="gray", vmin=0, vmax=255)
        axes[0, i].set_title("Original training")
        axes[1, i].set_title("Augmented training")
        axes[0, i].axis("off")
        axes[1, i].axis("off")
    fig.tight_layout()
    fig.savefig(output / "augmentation_review.png", dpi=130)
    plt.close(fig)
    augmented_vectors = vectors(model, augmented)
    aug_trials = []
    for seed in config["seeds"]:
        aug_trials.append(fit_head(
            np.concatenate([pooled["train"], augmented_vectors]), np.tile(y, 2),
            pooled["validation"], vy, output / f"augmented-seed{seed}", lr, dropout, seed))
    aug_mean = float(np.mean([r["validation_average_precision"] for r in aug_trials]))
    use_aug = aug_mean >= baseline_mean + 0.01
    # Use the predeclared seed-42 representative, avoiding best-seed cherry-picking.
    selected = next(r for r in (aug_trials if use_aug else trials)
                    if r["seed"] == 42 and r["learning_rate"] == lr and r["dropout"] == dropout)
    trained_head = keras.models.load_model(output / selected["run"] / "best.keras", compile=False)
    model.get_layer("logit").set_weights(trained_head.get_layer("logit").get_weights())
    model.get_layer("dropout").rate = dropout
    frozen_scores = scores(trained_head, pooled["validation"])
    model.save(output / "frozen.keras")
    frozen_metrics = metrics(vy, frozen_scores)
    del pooled, augmented_vectors, trained_head
    gc.collect()

    lower, _ = extract(model, images["train"])
    val_lower, _ = extract(model, images["validation"])
    if use_aug:
        aug_lower, _ = extract(model, augmented)
        lower = np.concatenate([lower, aug_lower])
        y = np.tile(y, 2)
        del aug_lower
    del augmented
    keras.utils.set_random_seed(42)
    unfreeze_vgg_block5(model)
    branch = upper_block(model)
    fine_dir = output / "finetuned"
    fine_dir.mkdir()
    trained = fit_stage(branch, lower, y, val_lower, vy, fine_dir, 4, 1e-5, 16, seed=42)
    fine_scores = scores(trained, val_lower)
    for layer in model.get_layer("vgg16").layers:
        if layer.name.startswith("block5_") and layer.get_weights():
            layer.set_weights(trained.get_layer(layer.name).get_weights())
    model.get_layer("logit").set_weights(trained.get_layer("logit").get_weights())
    model.save(output / "finetuned.keras")
    plot(fine_dir)
    fine_metrics = metrics(vy, fine_scores)
    choose_fine = fine_metrics["validation_average_precision"] > frozen_metrics["validation_average_precision"]
    choice = "finetuned" if choose_fine else "frozen"
    restored = keras.models.load_model(output / f"{choice}.keras", compile=False)
    predictions = fine_scores if choose_fine else frozen_scores
    raw = np.repeat(images["validation"][:2], 3, axis=-1)
    np.testing.assert_allclose(scores(restored, raw), predictions[:2], rtol=1e-4, atol=1e-4)
    restored.save(output / "best.keras")
    frames["validation"].assign(score=predictions).to_csv(
        output / "validation_predictions.csv", index=False)
    summary.to_csv(output / "head_search_summary.csv", index=False)
    result = dict(best_head_lr=lr, best_head_dropout=dropout, head_mean_ap=baseline_mean,
                  augmented_mean_ap=aug_mean, augmentation_selected=bool(use_aug),
                  augmented_trials=aug_trials, seed_representative=42,
                  frozen=frozen_metrics, finetuned=fine_metrics, selected=choice,
                  seconds=time.perf_counter()-started,
                  model_sha256=hashlib.sha256((output / "best.keras").read_bytes()).hexdigest(),
                  bytes=(output / "best.keras").stat().st_size,
                  reload_cached_parity="passed")
    (output / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cohort", type=Path)
    p.add_argument("output", type=Path)
    run(**vars(p.parse_args()))
