"""Compare completed development runs using aggregate selection-set metrics."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def compare(artifacts, output):
    trials = json.loads((artifacts / "forest-v1/trials.json").read_text())
    forest = max(trials, key=lambda row: row["validation_average_precision"])
    cnn = json.loads((artifacts / "cnn-v1/metrics.json").read_text())
    vgg = json.loads((artifacts / "vgg-v1/metrics.json").read_text())
    models = [
        ("HOG + forest", forest), ("Initial custom CNN", cnn),
        ("Frozen VGG16", vgg["frozen"]), ("Fine-tuned VGG16", vgg["finetuned"]),
    ]
    continued = artifacts / "cnn-continued-v1/metrics.json"
    if continued.is_file():
        models.append(("Continued CNN", json.loads(continued.read_text())))
    optimized = artifacts / "vgg-search-v1/metrics.json"
    if optimized.is_file():
        result = json.loads(optimized.read_text())
        models.append(("Optimized VGG16", result[result["selected"]]))
    frame = pd.DataFrame([
        {"model": label, "average_precision": result["validation_average_precision"],
         "roc_auc": result["validation_roc_auc"]}
        for label, result in models])
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "model_comparison.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharey=True)
    for axis, column, title in zip(
            axes, ["average_precision", "roc_auc"], ["Average precision", "ROC-AUC"]):
        axis.barh(frame.model, frame[column], color="#4477AA")
        axis.set(xlim=(0, 1), xlabel=title)
        for i, value in enumerate(frame[column]):
            axis.text(min(value + 0.015, 0.9), i, f"{value:.3f}", va="center")
    fig.suptitle("RSNA pediatric development comparison")
    fig.text(0.5, 0.02, "125 validation images / 59 patients. Used for model selection.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(output / "model_comparison.png", dpi=160)
    plt.close(fig)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("artifacts", type=Path)
    p.add_argument("output", type=Path)
    compare(**vars(p.parse_args()))
