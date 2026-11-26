"""Render recorded training metrics without loading any images or labels."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot(run):
    history = pd.read_csv(run / "history.csv")
    epochs = history.epoch + 1
    for metric, ylabel in [("loss", "Binary cross-entropy"), ("accuracy", "Accuracy")]:
        fig, axis = plt.subplots(figsize=(6, 4))
        axis.plot(epochs, history[metric], label="Training")
        axis.plot(epochs, history["val_" + metric], label="Validation")
        axis.set(xlabel="Epoch", ylabel=ylabel)
        axis.legend()
        fig.tight_layout()
        fig.savefig(run / f"{metric}.png", dpi=160)
        plt.close(fig)
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.plot(epochs, history.val_average_precision)
    axis.set(xlabel="Epoch", ylabel="Validation average precision", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(run / "average_precision.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    plot(p.parse_args().run)
