from research.freeze_selection import choose


def test_selection_tie_uses_loss_and_preserves_ap_priority():
    rows = [
        {"name": "a", "validation_ap": 0.71, "validation_bce": 0.5, "bytes": 10},
        {"name": "b", "validation_ap": 0.708, "validation_bce": 0.4, "bytes": 20},
        {"name": "c", "validation_ap": 0.69, "validation_bce": 0.1, "bytes": 1},
    ]
    assert choose(rows)["name"] == "b"
    assert choose(rows[:1] + rows[2:])["name"] == "a"
