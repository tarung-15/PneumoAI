"""Produce private Grad-CAM panels for predetermined validation error categories."""
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom
from PIL import Image
from scipy.special import expit, logit
from tensorflow import keras

from pneumoai_core import models  # Register the saved preprocessing layer.
from pneumoai_core.calibration import calibrated_scores
from pneumoai_core.gradcam import VGGGradCAM, align_heatmap
from pneumoai_core.preprocessing import prepare, model_input


def main():
    model_dir = Path("artifacts/vgg-search-v1")
    cohort = Path("artifacts/rsna-v1")
    output = Path("artifacts/gradcam-validation")
    output.mkdir(exist_ok=True)
    points = json.loads(Path("reports/evaluation/operating_points.json").read_text())
    point = points[model_dir.name]
    path = model_dir / "best.keras"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == point["artifact_sha256"]
    model = keras.models.load_model(path, compile=False)
    explainer = VGGGradCAM(model, point)
    rows = pd.read_csv(model_dir / "validation_predictions.csv")
    assert set(rows.partition) == {"validation"}
    rows["calibrated"] = calibrated_scores(logit(rows.score), point["calibration"])
    rows["positive"] = rows.calibrated >= point["threshold"]
    archive = Path("data/rsna-pneumonia-detection-challenge.zip")
    with ZipFile(archive) as source:
        members = {Path(n).stem: n for n in source.namelist()
                   if "stage_2_train_images/" in n and n.endswith(".dcm")}
        for (label, positive), group in rows.groupby(["label", "positive"]):
            # Extreme scores within each cell illustrate individual decisions.
            row = group.sort_values(["calibrated", "key"],
                                    ascending=[not positive, True]).iloc[0]
            raw = pydicom.dcmread(io.BytesIO(source.read(members[row.key]))).pixel_array
            assert hashlib.sha256(raw).hexdigest() == row.pixels
            buffer = io.BytesIO()
            Image.fromarray(raw).save(buffer, format="PNG")
            gray, geometry = prepare(buffer.getvalue())
            np.testing.assert_array_equal(gray, np.load(cohort/"images"/f"{row.key}.npy"))
            result = explainer.explain(gray)
            direct = float(model(model_input(gray, "vgg16")[None], training=False)[0, 0])
            np.testing.assert_allclose(result.logit, direct, atol=1e-5)
            np.testing.assert_allclose(expit(direct), row.score, atol=1e-5)
            assert result.positive == positive
            heat = align_heatmap(result.heatmap, geometry)
            fig, axes = plt.subplots(1, 3, figsize=(11, 4))
            axes[0].imshow(raw, cmap="gray")
            axes[1].imshow(heat, cmap="inferno", vmin=0, vmax=1)
            axes[2].imshow(raw, cmap="gray")
            axes[2].imshow(heat, cmap="inferno", vmin=0, vmax=1, alpha=0.65*heat)
            for ax, title in zip(axes, ["Original", "Grad-CAM", "Overlay"]):
                ax.set_title(title)
                ax.axis("off")
            cell = ("T" if label == positive else "F") + ("P" if positive else "N")
            status = "positive" if positive else "negative"
            fig.suptitle(f"{cell} | predicted {status} | opacity score {result.score:.4f}")
            fig.tight_layout()
            fig.savefig(output / f"{cell}.png")
            plt.close(fig)
            print(f"{cell} score={result.score:.5f} map_max={heat.max():.4f}")


if __name__ == "__main__":
    main()
