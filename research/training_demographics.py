"""Describe RSNA training demographics without reading reserved partitions."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pydicom


def describe(cohort, archive, output):
    frame = pd.read_csv(cohort / "train.csv")
    rows = []
    with ZipFile(archive) as z:
        for row in frame.itertuples():
            with z.open(f"stage_2_train_images/{row.key}.dcm") as stream:
                ds = pydicom.dcmread(
                    stream, stop_before_pixels=True,
                    specific_tags=["PatientAge", "ViewPosition"])
            age = str(ds.PatientAge).strip()
            years = int(age.rstrip("Y")) if age.rstrip("Y").isdigit() else None
            if years is None or not 0 <= years < 18:
                raise ValueError("Review unexpected age encoding")
            rows.append({"age_band": "1–5" if years <= 5 else "6–11" if years <= 11 else "12–17",
                         "view": str(ds.get("ViewPosition", "unknown")),
                         "source_class": row.source_class})
    data = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "training_images": len(data),
        "source_classes": data.source_class.value_counts().to_dict(),
        "age_bands": data.age_band.value_counts().sort_index().to_dict(),
        "views": data.view.value_counts().to_dict(),
    }
    (output / "training_demographics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    data.source_class.value_counts().plot.barh(ax=axes[0], color="#4477AA")
    axes[0].set(xlabel="Training images", ylabel="")
    data.age_band.value_counts().reindex(["1–5", "6–11", "12–17"], fill_value=0).plot.bar(
        ax=axes[1], rot=0, color="#228833")
    axes[1].set(xlabel="Age in years", ylabel="Training images")
    fig.suptitle("RSNA pediatric training cohort")
    fig.tight_layout()
    fig.savefig(output / "training_distribution.png", dpi=150)
    plt.close(fig)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cohort", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    describe(**vars(p.parse_args()))
