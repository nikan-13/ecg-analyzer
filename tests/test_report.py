"""Integrity checks for the public benchmark export."""

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_public_report():
    models = json.loads((ROOT / "results/comparison/models.json").read_text("utf8"))
    assert len(models) == 14
    ycounts = np.array([964, 553, 523, 498, 263])
    for model in models.values():
        assert list(model["labels"]) == ["NORM", "MI", "STTC", "CD", "HYP"]
        for target, stats in zip(ycounts, model["labels"].values()):
            grid = np.array(stats["grid"])
            assert grid.shape == (99, 4)
            assert np.all(grid.sum(axis=1) == 2203)
            assert np.all(grid[:, 2:].sum(axis=1) == target)
            assert np.all(np.diff(grid[:, 3]) <= 0)
            assert 0 <= stats["auc"] <= 1
    old = json.loads((ROOT / "results/metrics.json").read_text("utf8"))
    for tag, stats in models["CNN"]["labels"].items():
        assert round(stats["auc"], 4) == old["auc_per_class"][tag]
