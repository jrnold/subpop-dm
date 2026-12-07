"""Load the observed cells that baselines are fitted on and predictions are scored against."""

import duckdb
import numpy as np
import pandas as pd

from subpopdm import baselines, paths

CELLS = """
select s.survey, s.wave, s.qkey, s.group_id, s.n_eff, s.usable, s.shares, s.shares_sub,
       s.floor_tvd_sub, s.floor_wd_sub, i.base_key, i.option_labels, i.option_kinds,
       i.is_ordinal, i.ordinal_positions, sp.protocol_a,
       sp.protocol_b_train, sp.stem_split, sp.time_split, g.group_role, g.in_subpop22
from '{shares}' s
join '{items}' i using (survey, wave, qkey)
join '{splits}' sp using (survey, wave, qkey)
join '{groups}' g using (group_id)
"""


def _array(x: object) -> np.ndarray:
    """A float array with masked or null entries as NaN (DuckDB returns masked arrays)."""
    return np.ma.asarray(x, dtype=float).filled(np.nan)


def load() -> pd.DataFrame:
    """One row per stored cell with substantive responses, with ``p``, ``nonsub``, ``optkey``,
    ``K`` and ``positions`` (ordinal positions of the substantive options, NaN off the
    scale)."""
    df = duckdb.sql(
        CELLS.format(
            shares=paths.PROCESSED / "shares.parquet",
            items=paths.PROCESSED / "items.parquet",
            splits=paths.PROCESSED / "item_splits.parquet",
            groups=paths.PROCESSED / "group_splits.parquet",
        )
    ).df()
    sub = [np.array([k == "substantive" for k in kinds]) for kinds in df["option_kinds"]]
    df["p"] = [_array(p) for p in df["shares_sub"]]
    df["nonsub"] = [float(_array(s)[~m].sum()) for s, m in zip(df["shares"], sub, strict=True)]
    df["positions"] = [_array(pos)[m] for pos, m in zip(df["ordinal_positions"], sub, strict=True)]
    df["optkey"] = [
        baselines.option_key(list(lab), list(kind))
        for lab, kind in zip(df["option_labels"], df["option_kinds"], strict=True)
    ]
    df["K"] = [len(p) for p in df["p"]]
    ok = np.array([not np.isnan(p).any() for p in df["p"]])
    return (
        df.loc[ok]
        .drop(columns=["shares", "shares_sub", "ordinal_positions"])
        .reset_index(drop=True)
    )
