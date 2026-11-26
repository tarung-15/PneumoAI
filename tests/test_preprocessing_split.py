from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from pneumoai_core.preprocessing import model_input, prepare
from research.split import partition


def test_geometry_and_scales():
    buf = BytesIO()
    Image.new("L", (50, 25), 200).save(buf, format="PNG")
    tensor, geom = prepare(buf.getvalue())
    assert geom.box == (0, 56, 224, 168)
    assert geom.original == (50, 25)
    rgb = model_input(tensor, "vgg16")
    assert rgb.shape == (224, 224, 3)
    assert rgb.max() == 200
    np.testing.assert_array_equal(rgb[:, :, 0], tensor[:, :, 0])
    assert model_input(tensor, "forest").max() == pytest.approx(200 / 255)


def test_seal_requires_patient_evidence(tmp_path):
    rows = [dict(key=str(i)+"k", pixels="hash"+str(i), label=["NORMAL","PNEUMONIA"][i%2],
                 split="test" if i<2 else "train") for i in range(102)]
    inventory = tmp_path / "inventory.csv"
    df = pd.DataFrame(rows)
    df.to_csv(inventory, index=False)
    link = tmp_path / "link.csv"
    ids = pd.DataFrame(dict(key=df.key, patient_id=["id"+k for k in df.key], source="fixture"))
    ids.loc[3, "patient_id"] = ids.loc[1, "patient_id"]
    review = tmp_path / "review_pairs.csv"
    pd.DataFrame(columns=["left","right","decision"]).to_csv(review, index=False)
    out = tmp_path / "splits"
    ids.iloc[:-1].to_csv(link, index=False)
    with pytest.raises(ValueError, match="Missing patient linkage"):
        partition(inventory, link, review, out)
    assert not out.exists()
    ids.to_csv(link, index=False)
    partition(inventory, link, review, out)
    combined = pd.concat(pd.read_csv(p) for p in out.glob("*.csv"))
    assert combined.groupby("patient_id").partition.nunique().max() == 1
    assert len(combined) == len(rows)-1
    assert len(combined[combined.partition=="test"]) == 2
