"""Audit one Kaggle ZIP without extracting or displaying held-out test images."""
import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def canonical_key(name):
    parts = PurePosixPath(name).parts
    if ("__MACOSX" in parts or len(parts) < 3 or
            parts[-1].startswith(".") or parts[-3] not in {"train", "val", "test"} or
            parts[-2] not in {"NORMAL", "PNEUMONIA"} or
            not parts[-1].lower().endswith((".jpg", ".jpeg", ".png"))):
        return None
    return "/".join(parts[-3:])


def audit(archive, output):
    output.mkdir(parents=True, exist_ok=True)
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    rows, rejected, aliases = [], [], []
    seen = {}
    samples = {}
    descriptors = []
    with ZipFile(archive) as z:
        for entry in z.infolist():
            key = canonical_key(entry.filename)
            if key is None:
                continue
            if entry.file_size > 10 * 1024 ** 2:
                rejected.append([entry.filename, "byte limit"])
                continue
            data = z.read(entry)
            sha = hashlib.sha256(data).hexdigest()
            if key in seen:
                if seen[key] != sha:
                    raise ValueError(f"Different content at repeated logical path {key}")
                aliases.append(entry.filename)
                continue
            seen[key] = sha
            split, label, filename = key.split("/")
            try:
                with Image.open(io.BytesIO(data)) as im:
                    if im.width * im.height > 16_000_000 or getattr(im, "n_frames", 1) != 1:
                        raise ValueError("unsupported size/frame count")
                    im.verify()
                with Image.open(io.BytesIO(data)) as im:
                    im.load()
                    pixels = im.convert("L")
                    raw = hashlib.sha256(str(pixels.size).encode() + pixels.tobytes()).hexdigest()
                    thumb = pixels.resize((9, 8), Image.Resampling.LANCZOS)
                    small = np.asarray(thumb)
                    dhash = np.packbits(small[:, 1:] > small[:, :-1]).tobytes().hex()
                    if split == "train" and len(samples.setdefault(label, [])) < 4:
                        samples[label].append(pixels.resize((192, 192)))
                    patch = np.asarray(pixels.resize((48, 48), Image.Resampling.LANCZOS),
                                       dtype=np.float32).ravel()
                    patch -= patch.mean()
                    descriptors.append(patch / max(float(np.linalg.norm(patch)), 1e-8))
                    rows.append(dict(member=entry.filename, key=key, split=split, label=label,
                                     width=im.width, height=im.height, mode=im.mode,
                                     sha256=sha, pixels=raw, dhash=dhash))
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                rejected.append([entry.filename, type(exc).__name__])
    df = pd.DataFrame(rows)
    df.to_csv(output / "inventory.csv", index=False)
    dup = df[df.duplicated("pixels", keep=False)]
    dup.to_csv(output / "pixel_duplicates.csv", index=False)
    pairs = []
    coarse_pairs = 0
    hashes = [int(x, 16) for x in df.dhash]
    for i, h in enumerate(hashes):
        for j in range(i):
            distance = (h ^ hashes[j]).bit_count()
            if distance <= 4:
                coarse_pairs += 1
                similarity = float(np.dot(descriptors[j], descriptors[i]))
                if similarity >= 0.98 or df.pixels.iat[i] == df.pixels.iat[j]:
                    pairs.append((df.key.iat[j], df.key.iat[i], distance, similarity))
    pd.DataFrame(pairs, columns=["left", "right", "distance", "similarity"]).to_csv(
        output / "review_pairs.csv", index=False)
    counts = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    counts.plot.bar(rot=0, ylabel="Decoded images")
    plt.tight_layout()
    plt.savefig(output / "class_counts.png")
    plt.close()
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for row, label in zip(axes, ["NORMAL", "PNEUMONIA"]):
        for ax, preview in zip(row, samples[label]):
            ax.imshow(preview, cmap="gray")
            ax.set_title(label)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "development_examples.png")
    plt.close(fig)
    report = dict(archive_sha256=digest, images=len(df), repeated_paths=len(aliases),
                  failures=rejected, counts=counts.to_dict(orient="index"),
                  dimensions=df[["width", "height"]].describe().round(2).to_dict(),
                  modes=dict(Counter(df["mode"])), extra_exact_pixel_copies=len(df)-df.pixels.nunique(),
                  cross_split_exact_groups=int((dup.groupby("pixels").split.nunique()>1).sum()),
                  coarse_pairs=coarse_pairs, near_pair_candidates=len(pairs))
    (output / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/audit"))
    args = parser.parse_args()
    audit(args.archive, args.output)
