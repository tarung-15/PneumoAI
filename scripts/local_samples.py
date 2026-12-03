"""Create four private demonstration inputs from existing validation tensors."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import logit

from pneumoai_core.calibration import calibrated_scores


def main():
    target = Path("artifacts/local-demo-samples")
    target.mkdir(parents=True, exist_ok=True)
    cohort = Path("artifacts/rsna-v1")
    model = Path("artifacts/vgg-search-v1")
    point = json.loads(Path("reports/evaluation/operating_points.json").read_text())[model.name]
    rows = pd.read_csv(model / "validation_predictions.csv")
    assert set(rows.partition) == {"validation"}
    rows["calibrated"] = calibrated_scores(logit(rows.score), point["calibration"])
    rows["positive"] = rows.calibrated >= point["threshold"]
    entries = []
    for (label, positive), group in rows.groupby(["label", "positive"]):
        row = group.sort_values(["calibrated", "key"], ascending=[not positive, True]).iloc[0]
        outcome = ("true" if label == positive else "false") + ("-positive" if positive else "-negative")
        key = "local-" + outcome
        pixels = np.load(cohort / "images" / f"{row.key}.npy", allow_pickle=False)
        assert pixels.shape == (224, 224, 1) and pixels.dtype == np.uint8
        buffer = io.BytesIO()
        Image.fromarray(pixels.squeeze()).save(buffer, format="PNG")
        data = buffer.getvalue()
        (target / (key + ".png")).write_bytes(data)
        entries.append(dict(sample_id=key, approved=True, sha256=hashlib.sha256(data).hexdigest(),
                            attribution="RSNA Pneumonia Detection Challenge / NIH, private local review",
                            modifications="224 by 224 grayscale validation tensor. Reference outcome: "
                            + outcome.replace("-", " ")))
    if len(entries) != 4:
        raise ValueError("Expected validation examples in all four outcome groups")
    staging = target / "samples.json.tmp"
    staging.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    staging.replace(target / "samples.json")
    print("Prepared four private samples under artifacts/local-demo-samples.")


if __name__ == "__main__":
    main()
