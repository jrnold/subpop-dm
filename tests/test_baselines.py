import numpy as np
import pandas as pd
import pytest

from subpopdm import baselines, metrics
from subpopdm.groups import OVERALL

OPT = "agree|disagree"


def _cells() -> pd.DataFrame:
    rows = []
    # Two waves of the same question, and a second question with the same options.
    for wave, qkey, top, dem in [
        (1, "Q_W1", [0.5, 0.5], [0.8, 0.2]),
        (2, "Q_W2", [0.6, 0.4], [0.9, 0.1]),
        (2, "R_W2", [0.3, 0.7], [0.5, 0.5]),
    ]:
        for gid, p in [(OVERALL, top), ("POLPARTY=Democrat", dem)]:
            rows.append(
                {
                    "survey": "ATP",
                    "wave": wave,
                    "qkey": qkey,
                    "group_id": gid,
                    "base_key": qkey.split("_W")[0],
                    "p": np.array(p),
                    "nonsub": 0.1,
                    "optkey": OPT,
                    "K": 2,
                }
            )
    return pd.DataFrame(rows)


def test_option_key_keeps_substantive_labels_only() -> None:
    key = baselines.option_key(["Agree ", "Disagree", "Refused"], ["substantive"] * 2 + ["refused"])
    assert key == OPT


def test_uniform() -> None:
    pred = baselines.uniform(_cells())
    assert all(np.allclose(p, [0.5, 0.5]) for p in pred["pred"])
    assert pred["pred_nonsub"].isna().all()


def test_optionset_means_use_training_cells_only() -> None:
    cells = _cells()
    train = cells["qkey"] == "Q_W1"
    pooled = baselines.optionset_mean(cells, train)
    assert np.allclose(pooled["pred"].iloc[0], [0.65, 0.35])
    by_group = baselines.optionset_group_mean(cells, train)
    dem = by_group[by_group["group_id"] == "POLPARTY=Democrat"]
    assert all(np.allclose(p, [0.8, 0.2]) for p in dem["pred"])


def test_topline_is_each_items_overall() -> None:
    pred = baselines.topline(_cells())
    r = pred[(pred["qkey"] == "R_W2") & (pred["group_id"] != OVERALL)]
    assert np.allclose(r["pred"].iloc[0], [0.3, 0.7])


def test_topline_shift_reproduces_training_shift() -> None:
    cells = _cells()
    train = cells["qkey"] == "Q_W1"
    pred = baselines.topline_shift(cells, train, eps=0.0)
    dem = pred[(pred["qkey"] == "Q_W1") & (pred["group_id"] == "POLPARTY=Democrat")]
    assert np.allclose(dem["pred"].iloc[0], [0.8, 0.2])
    # Overall cells were not part of the shift, so they predict the topline.
    over = pred[(pred["qkey"] == "R_W2") & (pred["group_id"] == OVERALL)]
    assert np.allclose(over["pred"].iloc[0], [0.3, 0.7])


def test_persistence_uses_the_previous_wave_of_the_same_question() -> None:
    pred = baselines.persistence(_cells())
    assert set(pred["qkey"]) == {"Q_W2"}
    dem = pred[pred["group_id"] == "POLPARTY=Democrat"]
    assert np.allclose(dem["pred"].iloc[0], [0.8, 0.2])


def test_kl_is_zero_for_identical_and_finite_for_zeros() -> None:
    p = np.array([[0.5, 0.5, 0.0]])
    assert metrics.kl(p, p, eps=1e-4)[0] == pytest.approx(0.0, abs=1e-3)
    assert np.isfinite(metrics.kl(p, np.array([[1.0, 0.0, 0.0]]), eps=1e-4)[0])
