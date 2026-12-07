"""Reference baselines (rung 1). Each predicts the substantive shares of every stored cell.

The input is one row per cell with columns ``survey, wave, qkey, group_id`` (the key), ``p``
(observed substantive shares, a NumPy array), ``nonsub`` (share answering DK or refused),
``optkey`` (the item's substantive option labels), ``K`` (number of substantive options),
``base_key`` (qkey without the wave suffix), ``n_eff`` and one boolean column per training set.

Each baseline returns the key, ``pred`` (an array over the substantive options) and
``pred_nonsub`` (NaN when the baseline doesn't predict it).

- ``uniform``: equal shares.
- ``optionset_mean``: the mean training distribution over items with the same option labels.
  Needs no question text, so it is the floor for new questions.
- ``optionset_group_mean``: the same, per group, so it carries a group's average lean on a
  scale. Falls back to ``optionset_mean`` for groups never seen in training.
- ``topline``: the item's own Overall shares. Uses the test item's topline, so it belongs to
  the "topline given" task, not to new-question prediction.
- ``topline_shift``: the topline, shifted by the group's mean log-ratio to Overall on items with
  the same option labels in training. Falls back to ``topline``.
- ``persistence``: the same group's shares on the same question (same base key and options) in
  the latest earlier wave. Missing when the question wasn't asked before.
"""

import numpy as np
import pandas as pd

from subpopdm import options
from subpopdm.groups import OVERALL

KEY = ["survey", "wave", "qkey", "group_id"]
ITEM = ["survey", "wave", "qkey"]


option_key = options.option_key


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / x.sum(axis=-1, keepdims=True)


def _frame(cells: pd.DataFrame, pred: list[np.ndarray], nonsub: np.ndarray) -> pd.DataFrame:
    out = cells[KEY].copy()
    out["pred"] = pred
    out["pred_nonsub"] = nonsub
    return out


def _means(train: pd.DataFrame, by: list[str], col: str = "p") -> dict:
    """Mean of the array column ``col`` and of ``nonsub`` per value of ``by``."""
    out = {}
    for raw, g in train.groupby(by, sort=False):
        key = raw if len(by) > 1 else raw[0]
        out[key] = (np.vstack(g[col].to_numpy()).mean(axis=0), float(g["nonsub"].mean()))
    return out


def uniform(cells: pd.DataFrame) -> pd.DataFrame:
    pred = [np.full(k, 1.0 / k) for k in cells["K"]]
    return _frame(cells, pred, np.full(len(cells), np.nan))


def optionset_mean(cells: pd.DataFrame, train: pd.Series) -> pd.DataFrame:
    by_opt = _means(cells.loc[train], ["optkey"])
    pred, nonsub = [], []
    for opt, k in zip(cells["optkey"], cells["K"], strict=True):
        p, ns = by_opt.get(opt, (np.full(k, 1.0 / k), np.nan))
        pred.append(p)
        nonsub.append(ns)
    return _frame(cells, pred, np.array(nonsub))


def optionset_group_mean(cells: pd.DataFrame, train: pd.Series) -> pd.DataFrame:
    by_opt = _means(cells.loc[train], ["optkey"])
    by_grp = _means(cells.loc[train], ["optkey", "group_id"])
    pred, nonsub = [], []
    for opt, gid, k in zip(cells["optkey"], cells["group_id"], cells["K"], strict=True):
        p, ns = by_grp.get((opt, gid)) or by_opt.get(opt, (np.full(k, 1.0 / k), np.nan))
        pred.append(p)
        nonsub.append(ns)
    return _frame(cells, pred, np.array(nonsub))


def _overall(cells: pd.DataFrame) -> pd.DataFrame:
    top = cells.loc[cells["group_id"] == OVERALL, [*ITEM, "p", "nonsub"]]
    top = top.rename(columns={"p": "top", "nonsub": "top_nonsub"})
    return cells[[*KEY, "optkey"]].merge(top, on=ITEM, how="left", validate="many_to_one")


def topline(cells: pd.DataFrame) -> pd.DataFrame:
    m = _overall(cells)
    return _frame(cells, list(m["top"]), m["top_nonsub"].to_numpy())


def topline_shift(cells: pd.DataFrame, train: pd.Series, eps: float) -> pd.DataFrame:
    m = _overall(cells)
    m["p"] = cells["p"].to_numpy()
    m["nonsub"] = cells["nonsub"].to_numpy()
    tr = m.loc[train.to_numpy() & (m["group_id"] != OVERALL).to_numpy()].copy()
    tr["shift"] = [
        np.log(p + eps) - np.log(t + eps) for p, t in zip(tr["p"], tr["top"], strict=True)
    ]
    shifts = _means(tr, ["optkey", "group_id"], col="shift")
    pred = []
    for opt, gid, top in zip(m["optkey"], m["group_id"], m["top"], strict=True):
        s = shifts.get((opt, gid))
        pred.append(top if s is None else _normalize((top + eps) * np.exp(s[0])))
    return _frame(cells, pred, m["top_nonsub"].to_numpy())


def persistence(cells: pd.DataFrame) -> pd.DataFrame:
    key = ["survey", "base_key", "optkey", "group_id"]
    waves = cells[[*key, "wave", "p", "nonsub"]].sort_values([*key, "wave"])
    waves = waves[~waves.duplicated([*key, "wave"])].copy()
    by = waves.groupby(key, sort=False)
    waves["prev"] = by["p"].shift(1)
    waves["prev_nonsub"] = by["nonsub"].shift(1)
    m = cells[[*key, "wave"]].merge(
        waves[[*key, "wave", "prev", "prev_nonsub"]], on=[*key, "wave"], how="left"
    )
    has = m["prev"].notna().to_numpy()
    out = _frame(cells, list(m["prev"]), m["prev_nonsub"].to_numpy())
    return out[has]
