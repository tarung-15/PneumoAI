"""Publish aggregate search outcomes without private predictions or images."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def report(run, output):
    result = json.loads((run / "metrics.json").read_text())
    trials = json.loads((run / "trials.json").read_text())
    if len(trials) != 8 or len(result["augmented_trials"]) != 2:
        raise ValueError("The predeclared search has not completed")
    rows = [dict(row, augmented=False) for row in trials]
    rows += [dict(row, augmented=True) for row in result["augmented_trials"]]
    frame = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "optimization_trials.csv", index=False)
    grouped = frame.groupby(["learning_rate", "dropout", "augmented"])[
        "validation_average_precision"].agg(["mean", "min", "max", "std"]).reset_index()
    grouped.to_csv(output / "optimization_summary.csv", index=False)
    labels = [
        f"LR {r.learning_rate:g}, dropout {r.dropout:g}" +
        (" + augmentation" if r.augmented else "")
        for r in grouped.itertuples()
    ]
    fig, axis = plt.subplots(figsize=(9, 5))
    axis.barh(labels, grouped["mean"], color="#4477AA")
    axis.errorbar(
        grouped["mean"], labels,
        xerr=[grouped["mean"] - grouped["min"], grouped["max"] - grouped["mean"]],
        fmt="none", color="black", capsize=3)
    axis.set(xlim=(0, 1), xlabel="Mean validation average precision")
    axis.set_title("VGG16 frozen-head search")
    fig.text(0.5, 0.02, "Bars show two-seed means; whiskers show their range.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(output / "optimization.png", dpi=150)
    plt.close(fig)
    aggregate = {key: value for key, value in result.items()
                 if key != "augmented_trials"}
    (output / "optimization_result.json").write_text(
        json.dumps(aggregate, indent=2), encoding="utf-8")
    print(grouped.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    report(**vars(p.parse_args()))
