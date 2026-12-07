"""Stage `scores`: score every model's predictions on every evaluation case.

Reads data/processed/predictions/**/*.parquet. Writes per-cell scores to
data/processed/scores.parquet (private: errors against observed shares) and the aggregate table
results/scores/summary.csv (means only, safe for git). The headline metrics on usable cells also
go through DVCLive to results/scores/dvclive/metrics.json, so `dvc exp show` compares runs.

Every item gets TVD, KL, excess TVD over the noise floor, and the proper scores Brier and
cross-entropy (raw, no noise correction; the group decomposition has the noise-corrected Brier).
Items on an ordered scale (ordinal_sets.yaml) also get WD, RPS and RIGN (ranked ignorance), on the
scale's options only, renormalized, and excess WD. Overall
cells are left out: the topline baseline predicts them exactly. Models
with training set A are scored on protocol A cases, B on protocol B cases, and "none" on both.
"""

import re

import duckdb
import numpy as np
import pandas as pd
import yaml
from dvclive import Live

from subpopdm import baselines, cases, cells, io, metrics, paths
from subpopdm.groups import OVERALL

METRICS = [
    "tvd",
    "excess_tvd",
    "kl",
    "wd",
    "excess_wd",
    "brier",
    "ce",
    "rps",
    "rign",
    "nonsub_ae",
]
HEADLINE = ["tvd", "kl", "excess_tvd", "wd"]


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def log_headline(summary: pd.DataFrame) -> None:
    """Log usable-cell means as ``<case>/<model>__<train_set>/<metric>`` with DVCLive."""
    usable = summary[summary["cells_filter"] == "usable"]
    with Live(
        dir=str(paths.RESULTS / "scores" / "dvclive"), dvcyaml=False, save_dvc_exp=False
    ) as live:
        for row in usable.itertuples():
            for metric in HEADLINE:
                value = getattr(row, metric)
                if pd.notna(value):
                    name = f"{slug(row.case)}/{row.model}__{row.train_set}/{metric}"
                    live.log_metric(name, round(float(value), 5), plot=False)


def score(obs: pd.DataFrame, pred: pd.DataFrame, kl_eps: float) -> pd.DataFrame:
    m = obs.merge(pred, on=baselines.KEY, how="inner", validate="one_to_many")
    out = []
    m["shape"] = [
        (k, tuple(None if np.isnan(x) else float(x) for x in pos) if o else None)
        for k, pos, o in zip(m["K"], m["positions"], m["is_ordinal"], strict=True)
    ]
    for (_, pos), g in m.groupby("shape", sort=False, dropna=False):
        P = np.vstack(g["p"].to_numpy())
        Q = np.vstack([np.asarray(q, dtype=float) for q in g["pred"]])
        s = g[[*baselines.KEY, "model", "train_set"]].copy()
        s["tvd"] = metrics.tvd(P, Q)
        s["kl"] = metrics.kl(P, Q, kl_eps)
        s["wd"] = (
            metrics.wasserstein(P, Q, np.array(pos, dtype=float)) if pos is not None else np.nan
        )
        s["brier"] = metrics.brier(P, Q)
        s["ce"] = metrics.cross_entropy(P, Q, kl_eps)
        if pos is not None:
            s["rps"] = metrics.rps(P, Q, np.array(pos, dtype=float))
            s["rign"] = metrics.rign(P, Q, np.array(pos, dtype=float), kl_eps)
        else:
            s["rps"] = s["rign"] = np.nan
        s["excess_tvd"] = s["tvd"] - g["floor_tvd_sub"].to_numpy()
        s["excess_wd"] = s["wd"] - g["floor_wd_sub"].to_numpy()
        s["nonsub_ae"] = np.abs(g["pred_nonsub"].to_numpy() - g["nonsub"].to_numpy())
        out.append(s)
    return pd.concat(out, ignore_index=True)


def cluster_summary(df: pd.DataFrame) -> dict:
    """Means of each metric with standard errors clustered by item."""
    row = {"items": df[baselines.ITEM].drop_duplicates().shape[0], "cells": len(df)}
    item = df["survey"] + ":" + df["wave"].astype(str) + ":" + df["qkey"]
    for col in METRICS:
        x = df[col].to_numpy()
        ok = ~np.isnan(x)
        n = ok.sum()
        row[f"{col}_cells"] = int(n)
        if n == 0:
            row[col] = row[f"{col}_se"] = np.nan
            continue
        mean = x[ok].mean()
        resid = pd.Series(x[ok] - mean).groupby(item[ok].to_numpy()).sum().to_numpy()
        row[col] = mean
        row[f"{col}_se"] = np.sqrt((resid**2).sum()) / n
    return row


def main() -> None:
    prm = yaml.safe_load((paths.ROOT / "params.yaml").read_text())["scores"]
    obs = cells.load()
    obs = obs[obs["group_id"] != OVERALL]
    preds = duckdb.sql(f"select * from '{paths.PROCESSED / 'predictions'}/**/*.parquet'").df()
    scored = score(obs, preds, prm["kl_eps"])
    io.write_parquet(
        scored, paths.PROCESSED / "scores.parquet", keys=[*baselines.KEY, "model", "train_set"]
    )
    cell_cases = duckdb.sql(
        cases.CELL_CASES.format(
            shares=paths.PROCESSED / "shares.parquet",
            items=paths.PROCESSED / "item_splits.parquet",
            groups=paths.PROCESSED / "group_splits.parquet",
        )
    ).df()
    case_cells = cell_cases.groupby("case").size().rename("case_cells")
    joined = scored.merge(cell_cases, on=baselines.KEY)
    joined = joined[(joined["train_set"] == "none") | (joined["train_set"] == joined["protocol"])]
    rows = []
    for (case, model, ts), g in joined.groupby(["case", "model", "train_set"]):
        for cell_filter, sel in (("usable", g[g["usable"]]), ("all", g)):
            rows.append(
                {"case": case, "model": model, "train_set": ts, "cells_filter": cell_filter}
                | cluster_summary(sel)
            )
    summary = pd.DataFrame(rows)
    summary["coverage"] = summary["cells"] / summary["case"].map(case_cells)
    out = paths.RESULTS / "scores"
    out.mkdir(parents=True, exist_ok=True)
    summary.round(5).to_csv(out / "summary.csv", index=False)
    log_headline(summary)
    show = summary[summary["cells_filter"] == "usable"]
    print(
        show[["case", "model", "train_set", "cells", "tvd", "kl", "wd"]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
