"""Create aggregate test reports and private error panels from frozen predictions."""
import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve


def calibration_bins(labels, score):
    rows = []
    labels, score = np.asarray(labels), np.asarray(score)
    bins = np.minimum((score * 8).astype(int), 7)
    for index in range(8):
        inside = bins == index
        if inside.any():
            rows.append({"left": index / 8, "right": (index + 1) / 8,
                         "count": int(inside.sum()),
                         "mean_score": float(score[inside].mean()),
                         "opacity_fraction": float(labels[inside].mean())})
    return pd.DataFrame(rows)


def report(run, cohort, output):
    results = json.loads((run / "results.json").read_text())
    points = json.loads((run / "operating_points.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (output / "operating_points.json").write_text(json.dumps(points, indent=2), encoding="utf-8")
    rows = []
    roc_figure, roc_axis = plt.subplots(figsize=(6, 5))
    pr_figure, pr_axis = plt.subplots(figsize=(6, 5))
    primary = results["primary"]
    for name, result in results["models"].items():
        frame = pd.read_csv(run / f"{name}-test.csv")
        score = frame.calibrated_score.to_numpy()
        label = frame.label.to_numpy()
        fpr, tpr, _ = roc_curve(label, score)
        precision, recall, _ = precision_recall_curve(label, score)
        roc_axis.plot(fpr, tpr, label=f"{name} ({result['calibrated']['roc_auc']:.3f})")
        pr_axis.plot(recall, precision,
                     label=f"{name} (AP {result['calibrated']['average_precision']:.3f})")
        rows.append(dict(
            model=name, **result["calibrated"],
            warm_p95_ms=result["latency"]["p95_ms"],
            artifact_mib=result["artifact_bytes"] / 1024 ** 2))
        calibrated = calibration_bins(label, score)
        raw = calibration_bins(label, frame.raw_score)
        calibrated.to_csv(output / f"{name}-calibration-bins.csv", index=False)
        fig, axis = plt.subplots(figsize=(6, 5))
        axis.plot([0, 1], [0, 1], "--", color="gray", label="Reference")
        axis.plot(raw.mean_score, raw.opacity_fraction, "o--", label="Raw score")
        axis.plot(calibrated.mean_score, calibrated.opacity_fraction, "o-", label="Calibrated score")
        axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Research annotation score",
                 ylabel="Observed opacity fraction", title=name)
        axis.legend()
        fig.tight_layout()
        fig.savefig(output / f"{name}-calibration.png", dpi=150)
        plt.close(fig)
        m = result["calibrated"]
        matrix = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        fig, axis = plt.subplots(figsize=(6, 5))
        axis.imshow(matrix, cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            axis.text(j, i, str(value), ha="center", va="center",
                      color="white" if value > matrix.max() / 2 else "black", fontsize=15)
        axis.set(xticks=[0, 1], yticks=[0, 1],
                 xticklabels=["No opacity", "Opacity"], yticklabels=["No opacity", "Opacity"],
                 xlabel="Predicted annotation", ylabel="Reference annotation", title=name)
        fig.tight_layout()
        fig.savefig(output / f"{name}-confusion.png", dpi=150)
        plt.close(fig)
        if name == primary:
            private_errors(frame, cohort, run / "error_examples.png")
    roc_axis.plot([0, 1], [0, 1], "--", color="gray")
    roc_axis.set(xlabel="False positive rate", ylabel="Sensitivity", title="Independent test ROC")
    roc_axis.legend(fontsize=8)
    roc_figure.tight_layout()
    roc_figure.savefig(output / "roc.png", dpi=150)
    plt.close(roc_figure)
    pr_axis.set(xlabel="Recall", ylabel="Precision", title="Independent test precision-recall")
    pr_axis.legend(fontsize=8)
    pr_figure.tight_layout()
    pr_figure.savefig(output / "precision_recall.png", dpi=150)
    plt.close(pr_figure)
    table = pd.DataFrame(rows)
    table.to_csv(output / "model_comparison.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, key, title in zip(axes, ["roc_auc", "average_precision"], ["ROC-AUC", "Average precision"]):
        axis.barh(table.model, table[key], color="#4477AA")
        axis.set(xlim=(0, 1), xlabel=title)
    fig.suptitle("Independent pediatric RSNA test, 256 images / 113 patients")
    fig.tight_layout()
    fig.savefig(output / "model_comparison.png", dpi=150)
    plt.close(fig)
    write_summary(results, output)
    print(table[["model", "accuracy", "precision", "recall", "specificity", "f1",
                 "roc_auc", "average_precision", "warm_p95_ms"]].to_string(index=False))


def private_errors(frame, cohort, path):
    false_positive = frame[(frame.label == 0) & (frame.prediction == 1)].sort_values(
        "calibrated_score", ascending=False).head(3)
    false_negative = frame[(frame.label == 1) & (frame.prediction == 0)].sort_values(
        "calibrated_score").head(3)
    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    for row, examples, title in zip(axes, [false_positive, false_negative],
                                     ["False positive", "False negative"]):
        for axis in row:
            axis.axis("off")
        for axis, item in zip(row, examples.itertuples()):
            image = np.load(cohort / "images" / f"{item.key}.npy")
            axis.imshow(image[..., 0], cmap="gray", vmin=0, vmax=255)
            axis.set_title(f"{title}\nAnnotation score {item.calibrated_score:.3f}")
    fig.suptitle("Post-test error examples against the RSNA annotation")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_summary(results, output):
    primary = results["primary"]
    result = results["models"][primary]
    metrics = result["calibrated"]
    ci = result["confidence_intervals_95"]
    names = {
        "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall / sensitivity",
        "specificity": "Specificity", "f1": "F1", "roc_auc": "ROC-AUC",
        "average_precision": "Average precision", "pr_auc_trapezoidal": "Trapezoidal PR-AUC",
        "false_positive_rate": "False positive rate", "false_negative_rate": "False negative rate",
        "log_loss": "Calibrated test log loss", "brier": "Brier score",
    }
    lines = [
        "# Independent evaluation", "",
        f"Generated {datetime.now(ZoneInfo('Asia/Kolkata')).isoformat(timespec='seconds')}.", "",
        f"The frozen primary model is **{primary}**. It was selected using development data.",
        "All models and calibration thresholds were frozen before test inference.",
        "The test partition contains 256 exams from 113 patients.", "",
        "| Metric | Estimate | Patient-cluster 95% interval |",
        "|---|---:|---:|",
    ]
    for key, label in names.items():
        value = metrics[key]
        interval = ci.get(key)
        estimate = "undefined" if value is None else f"{value:.4f}"
        bounds = "unavailable" if interval is None else f"{interval['lower']:.4f}–{interval['upper']:.4f}"
        lines.append(f"| {label} | {estimate} | {bounds} |")
    lines += [
        "", f"Confusion counts are TP {metrics['tp']}, TN {metrics['tn']}, "
        f"FP {metrics['fp']} and FN {metrics['fn']}.",
        f"The calibration-selected score threshold is {result['threshold']:.6f}.",
        f"Raw test log loss is {result['raw_at_0_5']['log_loss']:.4f}.",
        f"Warm CPU single-image p95 is {result['latency']['p95_ms']:.2f} ms across 100 calls.",
        "That timing starts with a resident 224×224 tensor and includes input adaptation or HOG. "
        "Image decoding, HTTP, cold startup and hosted service limits require separate measurements.", "",
        "## Experimental goals", "",
        "| Metric | Goal | Observed | Cohort result |", "|---|---:|---:|---|",
    ]
    for key, target in {"accuracy": 0.90, "precision": 0.90, "recall": 0.95,
                        "f1": 0.90, "roc_auc": 0.95, "specificity": 0.85}.items():
        value = metrics[key]
        status = "Reached" if value is not None and value >= target else "Below goal"
        observed = "undefined" if value is None else f"{value:.4f}"
        lines.append(f"| {names[key]} | {target:.2f} | {observed} | {status} |")
    lines += [
        "", "These are research goals. Clinical acceptance requires separate intended-use validation.", "",
        "## Interpretation and limits", "",
        "The target is a radiographic opacity annotation associated with possible pneumonia. "
        "Positive and negative model outputs describe that annotation task.",
        "The negative class includes both normal and other abnormal exams.",
        "The operating point targets empirical calibration sensitivity of at least 0.95. "
        "Its test sensitivity and specificity are measured independently here.",
        "No model or threshold was selected using these test outcomes. Further model changes "
        "require new independent evidence.",
        "The 1,000-replicate intervals resample whole patients and preserve their serial exams. "
        "They condition on the fitted model, calibrator and threshold. "
        "They do not quantify model-training variation or future-hospital performance.",
        "The calibration partition contains 128 images from 54 patients. Its fit metrics are "
        "apparent estimates and are stored separately in operating_points.json.",
        "Training coverage is concentrated in older children, with only 48 training images at ages 1–5. "
        "External-site validation and prospective clinical validation remain pending.",
        "An opacity annotation and a calibrated research score cannot establish a clinical cause "
        "or guide treatment.",
        "", "## Files and definitions", "",
        "[All metrics and intervals](results.json) · [Frozen operating settings](operating_points.json) · "
        "[Model comparison](model_comparison.csv) · [ROC](roc.png) · "
        "[Precision-recall](precision_recall.png)",
        "Per-model confusion and calibration figures accompany these files. Calibration-bin tables "
        "include the sample count in every occupied bin. Private error panels remain under artifacts/.",
        "Average precision weights precision by recall increments. The trapezoidal PR-AUC uses "
        "linear interpolation, so these summaries can differ. "
        "[Scikit-learn metric definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)",
        "Brier score and log loss measure both score reliability and discrimination. "
        "Interpret them alongside the independent calibration curves and bin counts. "
        "[Scikit-learn calibration guide](https://scikit-learn.org/stable/modules/calibration.html)", "",
    ]
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("cohort", type=Path)
    p.add_argument("output", type=Path)
    report(**vars(p.parse_args()))
