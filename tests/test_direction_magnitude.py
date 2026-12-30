"""Direction and magnitude of group differences: cases with a known answer."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import direction_magnitude as dm

from subpopdm import baselines


def frame(scales: dict[str, float]) -> pd.DataFrame:
    """Models whose gaps between groups are the observed ones times a factor."""
    rng = np.random.default_rng(3)
    rows = []
    for i in range(12):
        gap = rng.uniform(-0.1, 0.1, 6)
        gap -= gap.mean()
        for g, x in enumerate(gap):
            for model, s in scales.items():
                item = dict.fromkeys(baselines.ITEM, f"q{i:02d}")
                p, pred = [0.5 + x, 0.5 - x], [0.5 + s * x, 0.5 - s * x]
                rows.append({**item, "group_id": g, "model": model, "p": np.array(p),
                             "pred": pred, "n_sub": 1e9})  # fmt: skip
    return pd.DataFrame(rows)


def test_scaled_and_reversed_gaps():
    df = frame({"right": 1, "double": 2, "reversed": -1})
    pairs = [("right", "double"), ("right", "reversed")]
    t = dm.table(df, pairs, n_boot=50).set_index(["model", "versus", "metric"])
    v = t["value"]
    assert np.isclose(v["double", "", "direction"], 1)
    assert np.isclose(v["double", "", "magnitude"], 2)
    assert np.isclose(v["reversed", "", "direction"], -1)
    assert np.isclose(v["right", "double", "direction_diff"], 0)
    # The same draws for both models, so an exact ratio has no spread.
    ratio = t.loc[("right", "double", "magnitude_ratio"), ["value", "lo", "hi"]]
    np.testing.assert_allclose(ratio.astype(float), 0.5)
    assert np.isclose(v["right", "reversed", "direction_diff"], 2)


def test_questions_with_one_group_are_left_out():
    df = frame({"right": 1, "double": 2})
    first = df[baselines.ITEM[0]] == "q00"
    df = df[~first | (df["group_id"] == 0)]
    assert set(dm.table(df, [], n_boot=5)["n_questions"]) == {11}


def test_points_add_up_to_the_total():
    df = frame({"right": 1, "double": 2, "half": 0.5})
    t = dm.table(df, [("right", "double")], n_boot=5).set_index(["model", "versus", "metric"])
    v = t["value"]
    names = [f"{a}_{b}" for a in ("overall", "group") for b in ("resolution", "calibration")]
    for key, end in [(("double", ""), ""), (("half", ""), ""), (("right", "double"), "_diff")]:
        total = sum(v[(*key, f"points_{n}{end}")] for n in names)
        assert np.isclose(total, v[(*key, f"points_total{end}")], atol=1e-3)
    # Doubling the gaps costs calibration, not resolution.
    assert np.isclose(v["right", "double", "points_group_resolution_diff"], 0, atol=1e-3)
    assert v["right", "double", "points_group_calibration_diff"] > 1
