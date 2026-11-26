"""Build sealed, group-disjoint manifests from independently verified linkage."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def partition(inventory, linkage, review, output):
    df = pd.read_csv(inventory)
    identity = pd.read_csv(linkage, dtype=str)
    if not {"key", "patient_id", "source"}.issubset(identity):
        raise ValueError("Linkage must contain key, patient_id, and evidence source.")
    df = df.merge(identity, on="key", how="left", validate="one_to_one")
    if df[["patient_id", "source"]].fillna("").apply(lambda s: s.str.strip().eq("")).any().any():
        raise ValueError("Missing patient linkage or evidence. Refusing to partition.")
    pairs = pd.read_csv(review)
    if not {"left", "right", "decision"}.issubset(pairs.columns):
        raise ValueError("Supply all near-copy candidates with reviewed decisions.")
    expected = pd.read_csv(inventory.parent / "review_pairs.csv")
    matched = expected[["left", "right"]].merge(pairs, on=["left", "right"], how="outer", indicator=True,
                             validate="one_to_one")
    if not matched._merge.eq("both").all() or not matched.decision.isin(["duplicate", "distinct"]).all():
        raise ValueError("Incomplete review ledger")
    if (df.groupby("pixels").label.nunique() > 1).any():
        raise ValueError("Conflicting labels on identical images require adjudication.")
    parent = {key: key for key in df.key}

    def root(key):
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def join(a, b):
        parent[root(a)] = root(b)

    for column in ["patient_id", "pixels"]:
        for _, group in df.groupby(column):
            first = group.key.iat[0]
            for key in group.key.iloc[1:]:
                join(first, key)
    for row in matched[matched.decision == "duplicate"].itertuples():
        join(row.left, row.right)
    df["group"] = df.key.map(root)
    held = set(df.loc[df.split == "test", "group"])
    test = df[df.split == "test"].copy()
    dev = df[~df.group.isin(held)].reset_index(drop=True)
    # Keep all official test rows for traceability and flag repeated pixel evidence.
    dev = dev.sort_values("key").drop_duplicates("pixels").reset_index(drop=True)
    dev["partition"] = "train"
    for fold, (_, indices) in enumerate(StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=42).split(dev, dev.label, dev.group)):
        if fold < 2:
            dev.loc[indices, "partition"] = ["validation", "calibration"][fold]
    test["partition"] = "test"
    manifest = pd.concat([dev, test], ignore_index=True)
    manifest["primary_metric_eligible"] = ~manifest.duplicated(["partition", "pixels"])
    if manifest.groupby("group").partition.nunique().max() != 1:
        raise RuntimeError("Group leakage")
    if manifest.groupby("partition").label.nunique().to_dict() != dict.fromkeys(
            ["train", "validation", "calibration", "test"], 2):
        raise ValueError("Each partition requires both classes.")
    output.mkdir(parents=True, exist_ok=False)
    for name, frame in manifest.groupby("partition"):
        frame.sort_values("key").to_csv(output / f"{name}.csv", index=False)
    metadata = {"excluded_development": len(df)-len(manifest),
                "counts": manifest.groupby(["partition","label"]).size().unstack().to_dict("index"),
                "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in output.glob("*.csv")}}
    (output / "seal.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ["inventory", "linkage", "review", "output"]:
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    partition(**vars(args))
